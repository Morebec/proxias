// Package openai is an OpenAI model for proxias, through the official SDK and
// its Chat Completions API: an proxias.LLM (NewLLM). The host builds the
// client (its key, timeout, retries), and chooses the model.
package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"iter"
	"mime"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/shared"

	"github.com/morebec/proxias"
)

// DefaultMaxTokens is the tokens an answer may take.
const DefaultMaxTokens = 4096

// LLM is an OpenAI model as an proxias.LLM. Make it with NewLLM.
type LLM struct {
	client    openai.Client
	model     string
	maxTokens int64
	// Effort is how much a reasoning model reasons before it answers: the
	// model's default when empty. A request's own Effort overrides it. Leave
	// both empty for a model that does not reason, which may refuse it.
	Effort proxias.Effort
	// Buffered has Complete read the answer whole, then hand it out, instead
	// of streaming it: by default its text is handed out as the model writes
	// it, its tool calls once the answer is whole (a reasoning the server
	// streams is not handed out; a buffered answer gives it).
	Buffered bool
}

var _ proxias.LLM = LLM{}

// NewLLM returns the model of the client as an proxias.LLM: the system prompt
// is system messages, the conversation is the API's (tool calls in the
// assistant's messages, their results as tool messages), and the answer is read
// streamed (Buffered reads it whole). A model's thinking (another vendor's) is
// not given to it: the API takes none.
func NewLLM(client openai.Client, model string) LLM {
	return LLM{client: client, model: model, maxTokens: DefaultMaxTokens}
}

// Complete asks the model, and hands out its answer: its text, and its tool
// calls. The SDK's errors are returned as
// they are (errors.As an *openai.Error).
func (m LLM) Complete(ctx context.Context, req proxias.LLMRequest) iter.Seq2[proxias.LLMChunk, error] {
	return func(yield func(proxias.LLMChunk, error) bool) {
		loaded, deferred := splitDeferred(req.Tools)
		conversation := req.Messages
		if len(deferred) > 0 {
			conversation = withIndex(conversation, deferred.index(req.Tools))
		}
		params := openai.ChatCompletionNewParams{
			Model:               m.modelOf(req),
			MaxCompletionTokens: openai.Int(m.maxTokens),
			Messages:            m.messages(conversation, deferred),
			ReasoningEffort:     shared.ReasoningEffort(m.effortOf(req)),
		}
		for _, tool := range loaded {
			params.Tools = append(
				params.Tools,
				openai.ChatCompletionFunctionTool(
					shared.FunctionDefinitionParam{
						Name:        tool.ID,
						Description: openai.String(tool.Description),
						Parameters:  m.parameters(tool.InputSchema),
					},
				),
			)
		}
		if len(deferred) == 0 {
			m.ask(ctx, params, yield)
			return
		}
		params.Tools = append(params.Tools, deferred.tools()...)
		m.askWithDeferred(ctx, params, conversation, deferred, yield)
	}
}

// ask asks the model once, streamed unless Buffered.
func (m LLM) ask(
	ctx context.Context,
	params openai.ChatCompletionNewParams,
	yield func(proxias.LLMChunk, error) bool,
) {
	if m.Buffered {
		m.complete(ctx, params, yield)
		return
	}
	m.stream(ctx, params, yield)
}

// askWithDeferred asks the model, answers its describe_actions calls itself
// (handed out as opaque blocks, so that the session keeps them), and asks it
// again with the schemas, until it acts or answers; its run_action calls are
// handed out as the calls of their actions.
func (m LLM) askWithDeferred(
	ctx context.Context,
	params openai.ChatCompletionNewParams,
	conversation []proxias.LLMMessage,
	deferred deferredActions,
	yield func(proxias.LLMChunk, error) bool,
) {
	spoke := false // the model said something in an earlier round
	for round := 0; ; round++ {
		var (
			answer    []proxias.LLMPart
			reasoning strings.Builder
			text      strings.Builder
			acted     bool
			described bool
			stopped   bool
		)
		m.ask(ctx, params, func(chunk proxias.LLMChunk, err error) bool {
			if err != nil {
				stopped = true
				return yield(chunk, err)
			}
			switch {
			case chunk.ToolCall != nil && chunk.ToolCall.Name == describeActionsName:
				names := namesOf(chunk.ToolCall.Input)
				exchange := describedActions{
					CallID: chunk.ToolCall.ID,
					Names:  names,
					Answer: deferred.describe(names),
				}
				chunk = proxias.LLMChunk{Opaque: exchange.opaque()}
				answer = append(answer, proxias.LLMPart{Opaque: chunk.Opaque})
				described = true
			case chunk.ToolCall != nil && chunk.ToolCall.Name == runActionName:
				chunk.ToolCall = actionCallOf(chunk.ToolCall)
				acted = true
			case chunk.ToolCall != nil:
				acted = true
			case chunk.Thinking != nil:
				reasoning.WriteString(chunk.Thinking.Text)
			case chunk.Text != "":
				if spoke && text.Len() == 0 {
					// The text of an earlier round ended a paragraph.
					chunk.Text = "\n\n" + chunk.Text
				}
				text.WriteString(chunk.Text)
			}
			if !yield(chunk, nil) {
				stopped = true
				return false
			}
			return true
		})
		if stopped || !described || acted {
			return
		}
		if round+1 >= maxDescribeRounds {
			// The model never acted nor answered: its answer is cut, as one
			// too long.
			yield(proxias.LLMChunk{StopReason: proxias.StopReasonLength}, nil)
			return
		}
		spoke = spoke || text.Len() > 0

		said := []proxias.LLMPart{{Text: text.String()}}
		if reasoning.Len() > 0 {
			said = append([]proxias.LLMPart{{Thinking: &proxias.LLMThinking{Text: reasoning.String()}}}, said...)
		}
		conversation = append(slices.Clip(conversation), proxias.LLMMessage{
			Role:  proxias.LLMMessageRoleAssistant,
			Parts: slices.Concat(said, answer),
		})
		params.Messages = m.messages(conversation, deferred)
	}
}

// withIndex is the conversation with the index of the deferred actions after
// its first system message, who the agent is: the next ones may change at every
// call, and OpenAI caches a request up to the first change.
func withIndex(conversation []proxias.LLMMessage, index string) []proxias.LLMMessage {
	instructions := 0
	if len(conversation) > 0 && conversation[0].Role == proxias.LLMMessageRoleSystem {
		instructions = 1
	}
	indexed := make([]proxias.LLMMessage, 0, len(conversation)+1)
	indexed = append(indexed, conversation[:instructions]...)
	indexed = append(indexed, proxias.LLMMessage{
		Role:  proxias.LLMMessageRoleSystem,
		Parts: []proxias.LLMPart{{Text: index}},
	})
	return append(indexed, conversation[instructions:]...)
}

// modelOf is the request's model, or the LLM's when it names none.
func (m LLM) modelOf(req proxias.LLMRequest) string {
	if req.Model != "" {
		return req.Model
	}
	return m.model
}

// effortOf is the request's effort, or the LLM's when it names none.
func (m LLM) effortOf(req proxias.LLMRequest) proxias.Effort {
	if req.Effort != "" {
		return req.Effort
	}
	return m.Effort
}

// complete reads the model's answer whole, then hands it out: its reasoning,
// its text, its tool calls.
func (m LLM) complete(
	ctx context.Context,
	params openai.ChatCompletionNewParams,
	yield func(proxias.LLMChunk, error) bool,
) {
	completion, err := m.client.Chat.Completions.New(ctx, params)
	if err != nil {
		yield(proxias.LLMChunk{}, err)
		return
	}
	if len(completion.Choices) == 0 {
		return
	}
	choice := completion.Choices[0]
	message := choice.Message

	// An OpenAI-compatible server (DeepSeek, vLLM, Ollama) may send the
	// model's reasoning: it is its thinking, given before its answer.
	reasoning, ok := message.JSON.ExtraFields["reasoning_content"]
	if ok {
		var thinking string
		err := json.Unmarshal([]byte(reasoning.Raw()), &thinking)
		if err == nil && thinking != "" {
			if !yield(proxias.LLMChunk{Thinking: &proxias.LLMThinking{Text: thinking}}, nil) {
				return
			}
		}
	}

	if message.Content != "" &&
		!yield(proxias.LLMChunk{Text: message.Content}, nil) {
		return
	}
	if !m.yieldToolCalls(message, yield) {
		return
	}
	stop := m.mapStopReason(choice.FinishReason)
	if stop != "" {
		yield(proxias.LLMChunk{StopReason: stop}, nil)
	}
}

// stream reads the model's answer as it comes: each piece of its text as it
// is written, its tool calls once the answer is whole.
func (m LLM) stream(
	ctx context.Context,
	params openai.ChatCompletionNewParams,
	yield func(proxias.LLMChunk, error) bool,
) {
	// An OpenAI-compatible server tells the usage of a stream only when it is
	// asked to.
	params.StreamOptions = openai.ChatCompletionStreamOptionsParam{
		IncludeUsage: openai.Bool(true),
	}
	stream := m.client.Chat.Completions.NewStreaming(ctx, params)
	defer stream.Close()

	var answer openai.ChatCompletionAccumulator
	for stream.Next() {
		chunk := stream.Current()
		answer.AddChunk(chunk)
		if len(chunk.Choices) == 0 || chunk.Choices[0].Delta.Content == "" {
			continue
		}
		if !yield(proxias.LLMChunk{Text: chunk.Choices[0].Delta.Content}, nil) {
			return
		}
	}
	if err := stream.Err(); err != nil {
		yield(proxias.LLMChunk{}, err)
		return
	}
	if len(answer.Choices) == 0 {
		return
	}
	choice := answer.Choices[0]
	if !m.yieldToolCalls(choice.Message, yield) {
		return
	}
	stop := m.mapStopReason(choice.FinishReason)
	if stop != "" {
		yield(proxias.LLMChunk{StopReason: stop}, nil)
	}
}

// yieldToolCalls hands out the function calls of the message, and returns
// false when the reader stopped, or the arguments of one are not JSON (its
// error handed out).
func (m LLM) yieldToolCalls(
	message openai.ChatCompletionMessage,
	yield func(proxias.LLMChunk, error) bool,
) bool {
	for _, call := range message.ToolCalls {
		if call.Type != "function" {
			continue
		}
		var input map[string]any
		if call.Function.Arguments != "" {
			arguments := []byte(call.Function.Arguments)
			if err := json.Unmarshal(arguments, &input); err != nil {
				yield(
					proxias.LLMChunk{},
					fmt.Errorf(
						"openai: the arguments of %s are not "+
							"a JSON object: %w",
						call.Function.Name,
						err,
					),
				)
				return false
			}
		}
		toolCall := proxias.LLMChunk{
			ToolCall: &proxias.LLMToolCall{
				ID:    call.ID,
				Name:  call.Function.Name,
				Input: input,
			},
		}
		if !yield(toolCall, nil) {
			return false
		}
	}
	return true
}

// mapStopReason maps why the model stopped; it did not when it asks for tool
// calls (or a function, the legacy call).
func (m LLM) mapStopReason(finishReason string) proxias.StopReason {
	switch finishReason {
	case "tool_calls", "function_call":
		return ""
	case "length":
		return proxias.StopReasonLength
	case "content_filter":
		return proxias.StopReasonContentFilter
	}
	return proxias.StopReasonEndTurn
}

// messages is the conversation as the API's, in order: system messages as
// system messages, the user's text as user messages, the results of tools as
// tool messages, and the assistant's text and tool calls as its messages.
// Thinking
// parts are left out, and empty texts.
func (m LLM) messages(
	conversation []proxias.LLMMessage,
	deferred deferredActions,
) []openai.ChatCompletionMessageParamUnion {
	// Consecutive messages of the assistant are one: the API wants its tool
	// calls in one message, before their results.
	var merged []proxias.LLMMessage
	for _, message := range conversation {
		if message.Role != proxias.LLMMessageRoleAssistant {
			merged = append(merged, message)
			continue
		}
		last := len(merged) - 1
		if last >= 0 && merged[last].Role == proxias.LLMMessageRoleAssistant {
			merged[last].Parts = append(
				slices.Clip(merged[last].Parts),
				message.Parts...)
			continue
		}
		merged = append(merged, message)
	}
	params := make([]openai.ChatCompletionMessageParamUnion, 0, len(merged))
	// resultFiles are the files of the tool results, in a user message after
	// the last of them: a tool message holds only text, and the API takes no
	// other message between the results of one turn's calls.
	var resultFiles []openai.ChatCompletionContentPartUnionParam
	flushResultFiles := func() {
		if len(resultFiles) > 0 {
			params = append(params, openai.UserMessage(resultFiles))
			resultFiles = nil
		}
	}
	for _, message := range merged {
		if message.Role != proxias.LLMMessageRoleTool {
			flushResultFiles()
		}
		if message.Role == proxias.LLMMessageRoleSystem {
			var text []string
			for _, part := range message.Parts {
				if part.Text != "" {
					text = append(text, part.Text)
				}
			}
			if len(text) > 0 {
				params = append(params, openai.SystemMessage(strings.Join(text, "\n\n")))
			}
			continue
		}
		if message.Role == proxias.LLMMessageRoleAssistant {
			var (
				text      []string
				reasoning []string
				toolCalls []openai.ChatCompletionMessageToolCallUnionParam
				answers   []openai.ChatCompletionMessageParamUnion
			)
			for _, part := range message.Parts {
				if part.ToolCall != nil {
					if _, ok := deferred[part.ToolCall.Name]; ok {
						part.ToolCall = runActionCallOf(part.ToolCall)
					}
				}
				if exchange, ok := describedActionsFrom(part.Opaque); ok {
					part.ToolCall = &proxias.LLMToolCall{
						ID:    exchange.CallID,
						Name:  describeActionsName,
						Input: map[string]any{"names": exchange.Names},
					}
					answers = append(answers, openai.ToolMessage(exchange.Answer, exchange.CallID))
				}
				switch {
				case part.Thinking != nil && (part.Thinking.Signature != "" || part.Thinking.Redacted != ""):
					// Another vendor's thinking (Claude's): meaningless here.
				case part.Thinking != nil && part.Thinking.Text != "":
					reasoning = append(reasoning, part.Thinking.Text)
				case part.ToolCall != nil:
					input := part.ToolCall.Input
					if input == nil {
						input = map[string]any{}
					}
					// The input of a call was JSON.
					arguments, _ := json.Marshal(input)
					function := openai.
						ChatCompletionMessageFunctionToolCallFunctionParam{
						Name:      part.ToolCall.Name,
						Arguments: string(arguments),
					}
					call := openai.ChatCompletionMessageFunctionToolCallParam{
						ID:       part.ToolCall.ID,
						Function: function,
					}
					toolCalls = append(
						toolCalls,
						openai.ChatCompletionMessageToolCallUnionParam{
							OfFunction: &call,
						},
					)
				case part.Text != "":
					text = append(text, part.Text)
				}
			}
			if len(text) == 0 && len(toolCalls) == 0 {
				continue
			}
			assistant := openai.ChatCompletionAssistantMessageParam{
				ToolCalls: toolCalls,
			}
			if len(text) > 0 {
				content := openai.String(strings.Join(text, "\n\n"))
				assistant.Content = openai.
					ChatCompletionAssistantMessageParamContentUnion{
					OfString: content,
				}
			}
			// The model's reasoning is given back as the server sent it.
			if len(reasoning) > 0 {
				assistant.SetExtraFields(map[string]any{
					"reasoning_content": strings.Join(reasoning, "\n\n"),
				})
			}
			params = append(
				params,
				openai.ChatCompletionMessageParamUnion{OfAssistant: &assistant},
			)
			params = append(params, answers...)
			continue
		}
		var (
			text  []string
			parts []openai.ChatCompletionContentPartUnionParam
		)
		// flush adds the user's message of the text and files so far: its text
		// alone when it holds no file, as the API always took it.
		flush := func() {
			switch {
			case len(parts) > 0:
				params = append(params, openai.UserMessage(parts))
			case len(text) > 0:
				params = append(params, openai.UserMessage(strings.Join(text, "\n\n")))
			}
			text, parts = nil, nil
		}
		for _, part := range message.Parts {
			switch {
			case part.ToolResult != nil:
				flush()
				params = append(params, openai.ToolMessage(part.ToolResult.Content, part.ToolResult.CallID))
				if len(part.ToolResult.Files) > 0 {
					resultFiles = append(resultFiles, openai.TextContentPart(
						fmt.Sprintf("[files of the result of %s]", part.ToolResult.CallID)))
				}
				for _, file := range part.ToolResult.Files {
					resultFiles = append(resultFiles, newFileParts(file)...)
				}
			case part.File != nil:
				if len(parts) == 0 {
					for _, t := range text {
						parts = append(parts, openai.TextContentPart(t))
					}
				}
				parts = append(parts, newFileParts(*part.File)...)
			case part.Text != "" && len(parts) > 0:
				parts = append(parts, openai.TextContentPart(part.Text))
			case part.Text != "":
				text = append(text, part.Text)
			}
		}
		flush()
	}
	flushResultFiles()
	return params
}

// newFileParts returns a file as the model reads it, after its name: an image,
// text when its content reads as text (code, markup, data...), or else a file
// part of its media type (a PDF...), which the vendor reads or refuses: which
// files a model opens is its vendor's call.
func newFileParts(file proxias.File) []openai.ChatCompletionContentPartUnionParam {
	named := fmt.Sprintf("[file %s, %s]", file.Name, file.MediaType)
	mediaType := sanitizeMediaType(file.MediaType)
	dataURL := func() string {
		return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(file.Content)
	}
	switch {
	case isImage(mediaType):
		return []openai.ChatCompletionContentPartUnionParam{
			openai.TextContentPart(named),
			openai.ImageContentPart(openai.ChatCompletionContentPartImageImageURLParam{URL: dataURL()}),
		}
	case mediaType != pdfMediaType && readsAsText(file.Content):
		return []openai.ChatCompletionContentPartUnionParam{openai.TextContentPart(named + "\n" + string(file.Content))}
	}
	return []openai.ChatCompletionContentPartUnionParam{
		openai.TextContentPart(named),
		openai.FileContentPart(openai.ChatCompletionContentPartFileFileParam{
			FileData: openai.String(dataURL()),
			Filename: openai.String(file.Name),
		}),
	}
}

const pdfMediaType = "application/pdf"

// sanitizeMediaType returns a media type as the API names it: lowercase, without
// parameters ("text/csv; charset=utf-8" is text/csv), and image/jpeg for
// image/jpg.
func sanitizeMediaType(mediaType string) string {
	parsed, _, err := mime.ParseMediaType(mediaType)
	if err != nil {
		return strings.ToLower(mediaType)
	}
	if parsed == "image/jpg" {
		return "image/jpeg"
	}
	return parsed
}

// isImage tells whether a file of the media type is an image the API takes.
func isImage(mediaType string) bool {
	switch mediaType {
	case "image/jpeg", "image/png", "image/gif", "image/webp":
		return true
	}
	return false
}

// readsAsText tells whether a file's content is text, whatever its media type
// says (code, markup, data...): valid UTF-8 without a NUL byte.
func readsAsText(content []byte) bool {
	return utf8.Valid(content) && !bytes.Contains(content, []byte{0})
}

// parameters is a JSON Schema of an object as a function's parameters: an
// action without one takes none.
func (m LLM) parameters(schema map[string]any) shared.FunctionParameters {
	if schema == nil {
		return shared.FunctionParameters{
			"type":       "object",
			"properties": map[string]any{},
		}
	}
	return shared.FunctionParameters(schema)
}
