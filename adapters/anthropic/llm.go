// Package anthropic is Claude for proxias, through the official SDK: an
// proxias.LLM (NewLLM), and a counter of what the calls cost (UsageCounter).
// The host builds the client (its key, timeout, retries), and chooses the
// model.
package anthropic

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"iter"
	"mime"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/anthropics/anthropic-sdk-go"

	"github.com/morebec/proxias"
)

// DefaultMaxTokens is the tokens an answer may take.
const DefaultMaxTokens = 4096

// LLM is Claude as an proxias.LLM. Make it with NewLLM.
type LLM struct {
	client anthropic.Client
	model  anthropic.Model
	// MaxTokens is the tokens an answer may take: DefaultMaxTokens by default.
	MaxTokens int64
	// InstructionsTTL is how long the tools and the first system message (who
	// the agent is) stay cached: Claude's default (5 minutes) when empty, or
	// anthropic.CacheControlEphemeralTTLTTL1h for instructions that every
	// conversation shares and that a person may come back to after a pause.
	// Unused when Uncached.
	InstructionsTTL anthropic.CacheControlEphemeralTTL
	// Thinking configures Claude's thinking, sent as is when set: for example
	// adaptive thinking that returns a summary of it, {OfAdaptive:
	// &anthropic.ThinkingConfigAdaptiveParam{Display:
	// anthropic.ThinkingConfigAdaptiveDisplaySummarized}}. Unset, the model's
	// default applies. Its thinking blocks are handed out, and given back
	// signed as they came.
	Thinking anthropic.ThinkingConfigParamUnion
	// Effort is how much Claude spends on an answer, its thinking included:
	// the model's default when empty. A request's own Effort overrides it.
	// Models before Claude 4.6 refuse it.
	Effort proxias.Effort
	// Uncached sends nothing to cache, for calls whose start no later call
	// shares (a one-off question): a cache write costs more than reading the
	// input once.
	Uncached bool
	// Buffered has Complete read the answer whole, then hand it out, instead
	// of streaming it: by default its text and its thinking are handed out as
	// Claude writes them, each of its other blocks (thinking, tool calls) once
	// it is whole.
	Buffered bool
}

var _ proxias.LLM = LLM{}

// NewLLM returns the model of the client as an proxias.LLM: unless Uncached,
// the tools are cached, then the first system message, each at its own breakpoint,
// and so is the conversation so far (its automatic breakpoint moves to its end
// at every call, so the turns of a loop read it from the cache); the conversation is Claude's (tool
// calls as tool_use blocks, their results as tool_result blocks), and the
// answer is streamed (Buffered reads it whole).
func NewLLM(client anthropic.Client, model anthropic.Model) LLM {
	return LLM{
		client:    client,
		model:     model,
		MaxTokens: DefaultMaxTokens,
	}
}

// Complete asks Claude, and hands out its answer: its thinking, its text, and
// its tool calls. The
// SDK's errors are returned as they are (errors.As an *anthropic.Error).
func (m LLM) Complete(ctx context.Context, req proxias.LLMRequest) iter.Seq2[proxias.LLMChunk, error] {
	return func(yield func(proxias.LLMChunk, error) bool) {
		// The system messages that open the conversation are Claude's system
		// prompt; the API has no system turns.
		var system []anthropic.TextBlockParam
		instructions := 0
		// The first of them is who the agent is, the same at every call; the
		// next ones are what a system tells it, which may change at each.
		fixed := 0
		for _, message := range req.Messages {
			if message.Role != proxias.LLMMessageRoleSystem {
				break
			}
			for _, part := range message.Parts {
				if part.Text != "" {
					system = append(
						system,
						anthropic.TextBlockParam{Text: part.Text},
					)
				}
			}
			if instructions == 0 {
				fixed = len(system)
			}
			instructions++
		}

		params := anthropic.MessageNewParams{
			Model:     m.modelOf(req),
			MaxTokens: m.MaxTokens,
			System:    system,
			Messages:  m.mapMessages(req.Messages[instructions:], len(req.Tools) > 0, searchable(req.Tools)),
			Thinking:  m.Thinking,
			OutputConfig: anthropic.OutputConfigParam{
				Effort: anthropic.OutputConfigEffort(m.effortOf(req)),
			},
		}
		var index string
		params.Tools, index = m.mapTools(req.Tools)
		if index != "" {
			params.System = slices.Insert(params.System, fixed, anthropic.TextBlockParam{Text: index})
			fixed++
		}
		if !m.Uncached {
			m.markCachePoints(&params, fixed)
		}

		for range maxPauses {
			answer := m.stream
			if m.Buffered {
				answer = m.complete
			}
			message, ok := answer(ctx, params, yield)
			if !ok {
				return
			}
			if message.StopReason == anthropic.StopReasonPauseTurn {
				// Claude paused in a server tool's loop (its tool search): it
				// goes on from its answer so far, given back as it is.
				params.Messages = withAnswerSoFar(params.Messages, message.ToParam())
				continue
			}
			if stop := m.mapStopReason(message.StopReason); stop != "" {
				yield(proxias.LLMChunk{StopReason: stop}, nil)
			}
			return
		}
		yield(proxias.LLMChunk{StopReason: proxias.StopReasonLength}, nil)
	}
}

// maxPauses is how many times in one answer Claude may pause in a server
// tool's loop before the answer is cut, as one too long.
const maxPauses = 3

// withAnswerSoFar is the messages followed by Claude's answer so far, merged
// into the answer it paused in before, if any.
func withAnswerSoFar(messages []anthropic.MessageParam, answer anthropic.MessageParam) []anthropic.MessageParam {
	last := len(messages) - 1
	if last >= 0 && messages[last].Role == anthropic.MessageParamRoleAssistant {
		merged := slices.Clone(messages)
		merged[last].Content = slices.Concat(merged[last].Content, answer.Content)
		return merged
	}
	return append(slices.Clone(messages), answer)
}

// markCachePoints caches the tools, the fixed blocks that open the system prompt
// and the conversation, each at its own breakpoint: the tools rarely change, the
// fixed blocks now and then, the conversation at every call, so a change to one
// does not write the ones before it again. The tools and the fixed blocks are
// kept for InstructionsTTL; the rest of the system prompt, which may change at
// every call, is cached with the conversation, for Claude's default.
func (m LLM) markCachePoints(params *anthropic.MessageNewParams, fixed int) {
	instructions := anthropic.NewCacheControlEphemeralParam()
	instructions.TTL = m.InstructionsTTL
	markLastLoadedTool(params.Tools, instructions)
	if fixed > 0 {
		params.System[fixed-1].CacheControl = instructions
	}
	params.CacheControl = anthropic.NewCacheControlEphemeralParam()
}

// markLastLoadedTool puts the breakpoint on the last tool Claude is given up
// front: the API refuses one on a deferred tool, which is not in the prefix.
func markLastLoadedTool(tools []anthropic.ToolUnionParam, cacheControl anthropic.CacheControlEphemeralParam) {
	for i := len(tools) - 1; i >= 0; i-- {
		switch {
		case tools[i].OfToolSearchToolRegex20251119 != nil:
			tools[i].OfToolSearchToolRegex20251119.CacheControl = cacheControl
			return
		case tools[i].OfTool != nil && !tools[i].OfTool.DeferLoading.Value:
			tools[i].OfTool.CacheControl = cacheControl
			return
		}
	}
}

// mapTools is the actions as Claude's tools: the loaded ones first, then, when
// some are deferred, Claude's regex tool search and the deferred ones, which
// Claude loads by searching for them. The index lists the deferred ones, for
// the system prompt: Claude does not see them until it searches.
func (m LLM) mapTools(actions []proxias.ActionDescriptor) ([]anthropic.ToolUnionParam, string) {
	var loaded, deferred []anthropic.ToolUnionParam
	index := proxias.NewPrompt().AddSection(
		"Actions to look up",
		"These actions are not loaded. Before you call one, load it with "+
			toolSearchName+", searching for its exact name (^name$), "+
			"or for several at once (^prefix).",
	)
	for _, action := range actions {
		t := anthropic.ToolParam{
			Name:        action.ID,
			Description: anthropic.String(action.Description),
			InputSchema: m.inputSchema(action.InputSchema),
		}
		if !action.Deferred {
			loaded = append(loaded, anthropic.ToolUnionParam{OfTool: &t})
			continue
		}
		t.DeferLoading = anthropic.Bool(true)
		deferred = append(deferred, anthropic.ToolUnionParam{OfTool: &t})
		index.AddLabeledBulletPoint(action.ID, firstLine(action.Description))
	}
	if len(deferred) == 0 {
		return loaded, ""
	}

	search := anthropic.ToolUnionParam{OfToolSearchToolRegex20251119: &anthropic.ToolSearchToolRegex20251119Param{
		Type: anthropic.ToolSearchToolRegex20251119TypeToolSearchToolRegex20251119,
	}}
	loaded = append(loaded, search)
	return append(loaded, deferred...), index.String()
}

// searchable is the names of the deferred actions, which Claude's tool search
// loads; nil when none is, and Claude gets no search.
func searchable(actions []proxias.ActionDescriptor) map[string]bool {
	var names map[string]bool
	for _, action := range actions {
		if !action.Deferred {
			continue
		}
		if names == nil {
			names = map[string]bool{}
		}
		names[action.ID] = true
	}
	return names
}

// opaqueClaudeBlock is the key of an opaque block that holds one of Claude's
// blocks: an opaque block without it is another adapter's.
const opaqueClaudeBlock = "anthropic_block"

// claudeBlockFrom is the Claude block an opaque block holds, and false for
// another adapter's block.
func claudeBlockFrom(opaque json.RawMessage) (json.RawMessage, bool) {
	var wrapped map[string]json.RawMessage
	if err := json.Unmarshal(opaque, &wrapped); err != nil {
		return nil, false
	}
	block, ok := wrapped[opaqueClaudeBlock]
	return block, ok
}

// searchBlock is what the adapter reads of a tool search block: the search it
// belongs to, and the actions it loaded.
type searchBlock struct {
	ID        string `json:"id"`
	ToolUseID string `json:"tool_use_id"`
	Content   struct {
		ToolReferences []struct {
			ToolName string `json:"tool_name"`
		} `json:"tool_references"`
	} `json:"content"`
}

// searchIDOf is the ID of the search an opaque block belongs to: its call's,
// or its result's.
func searchIDOf(opaque json.RawMessage) string {
	var block searchBlock
	raw, _ := claudeBlockFrom(opaque)
	_ = json.Unmarshal(raw, &block) // another adapter's block has none
	return cmp.Or(block.ToolUseID, block.ID)
}

// staleSearches is the IDs of the searches that loaded an action the request
// no longer defers.
func staleSearches(conversation []proxias.LLMMessage, searchable map[string]bool) map[string]bool {
	stale := map[string]bool{}
	for _, message := range conversation {
		for _, part := range message.Parts {
			if len(part.Opaque) == 0 {
				continue
			}
			raw, ok := claudeBlockFrom(part.Opaque)
			if !ok {
				continue
			}
			var block searchBlock
			if err := json.Unmarshal(raw, &block); err != nil {
				continue
			}
			for _, reference := range block.Content.ToolReferences {
				if !searchable[reference.ToolName] {
					stale[block.ToolUseID] = true
				}
			}
		}
	}
	return stale
}

// toolSearchName is the name of Claude's regex tool search.
const toolSearchName = "tool_search_tool_regex"

// firstLine is the first line of a text: an action's description in an index.
func firstLine(text string) string {
	line, _, _ := strings.Cut(strings.TrimSpace(text), "\n")
	return line
}

// modelOf is the request's model, or the LLM's when it names none.
func (m LLM) modelOf(req proxias.LLMRequest) anthropic.Model {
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

// complete reads Claude's answer whole, then hands out its blocks. It returns
// the answer, and false when it was not read to its end.
func (m LLM) complete(
	ctx context.Context,
	params anthropic.MessageNewParams,
	yield func(proxias.LLMChunk, error) bool,
) (anthropic.Message, bool) {
	message, err := m.client.Messages.New(ctx, params)
	if err != nil {
		yield(proxias.LLMChunk{}, err)
		return anthropic.Message{}, false
	}
	for _, block := range message.Content {
		chunk, ok, err := m.chunkOf(block)
		if err != nil {
			yield(proxias.LLMChunk{}, err)
			return anthropic.Message{}, false
		}
		if !ok {
			continue
		}
		if !yield(chunk, nil) {
			return anthropic.Message{}, false
		}
	}
	return *message, true
}

// stream reads Claude's answer as it comes: each piece of its text and of its
// thinking as it is written, each other block once it is whole. It returns the
// answer, and false when it was not read to its end.
func (m LLM) stream(
	ctx context.Context,
	params anthropic.MessageNewParams,
	yield func(proxias.LLMChunk, error) bool,
) (anthropic.Message, bool) {
	stream := m.client.Messages.NewStreaming(ctx, params)
	defer stream.Close()

	var message anthropic.Message
	for stream.Next() {
		event := stream.Current()
		if err := message.Accumulate(event); err != nil {
			yield(proxias.LLMChunk{}, err)
			return anthropic.Message{}, false
		}
		switch e := event.AsAny().(type) {
		case anthropic.ContentBlockDeltaEvent:
			chunk, ok := m.deltaChunkOf(e.Delta)
			if !ok {
				continue
			}
			if !yield(chunk, nil) {
				return anthropic.Message{}, false
			}
		case anthropic.ContentBlockStopEvent:
			block := message.Content[e.Index]
			if block.Type == "text" {
				continue // its text is handed out already
			}
			chunk, ok, err := m.chunkOf(block)
			if err != nil {
				yield(proxias.LLMChunk{}, err)
				return anthropic.Message{}, false
			}
			if !ok {
				continue
			}
			if !yield(chunk, nil) {
				return anthropic.Message{}, false
			}
		}
	}
	if err := stream.Err(); err != nil {
		yield(proxias.LLMChunk{}, err)
		return anthropic.Message{}, false
	}
	return message, true
}

// deltaChunkOf is a piece of Claude's answer as a chunk: a piece of its text, or
// of its thinking (shown as it is written; the whole block, signed, follows);
// false for a piece that is none (empty, or of a tool call's input).
func (m LLM) deltaChunkOf(delta anthropic.RawContentBlockDeltaUnion) (proxias.LLMChunk, bool) {
	switch d := delta.AsAny().(type) {
	case anthropic.TextDelta:
		return proxias.LLMChunk{Text: d.Text}, d.Text != ""
	case anthropic.ThinkingDelta:
		return proxias.LLMChunk{ThinkingDelta: d.Thinking}, d.Thinking != ""
	}
	return proxias.LLMChunk{}, false
}

// newThinkingBlock is thinking as Claude's block, and false for thinking
// Claude did not sign: it takes back only its own.
func newThinkingBlock(thinking proxias.LLMThinking) (anthropic.ContentBlockParamUnion, bool) {
	switch {
	case thinking.Redacted != "":
		return anthropic.NewRedactedThinkingBlock(thinking.Redacted), true
	case thinking.Signature != "":
		return anthropic.NewThinkingBlock(thinking.Signature, thinking.Text), true
	}
	return anthropic.ContentBlockParamUnion{}, false
}

// chunkOf is a block of Claude's answer as a chunk, and false for a block
// that is none (an unknown type).
func (m LLM) chunkOf(block anthropic.ContentBlockUnion) (proxias.LLMChunk, bool, error) {
	var chunk proxias.LLMChunk
	switch b := block.AsAny().(type) {
	case anthropic.ThinkingBlock:
		chunk.Thinking = &proxias.LLMThinking{Text: b.Thinking, Signature: b.Signature}
	case anthropic.RedactedThinkingBlock:
		chunk.Thinking = &proxias.LLMThinking{Redacted: b.Data}
	case anthropic.TextBlock:
		chunk.Text = b.Text
	case anthropic.ServerToolUseBlock, anthropic.ToolSearchToolResultBlock:
		// Claude's tool search: given back as it came, in later calls.
		opaque, err := json.Marshal(map[string]any{opaqueClaudeBlock: block.ToParam()})
		if err != nil {
			return proxias.LLMChunk{}, false, fmt.Errorf("anthropic: cannot keep a %s block: %w", block.Type, err)
		}
		chunk.Opaque = opaque
	case anthropic.ToolUseBlock:
		var input map[string]any
		if len(b.Input) > 0 {
			if err := json.Unmarshal(b.Input, &input); err != nil {
				return proxias.LLMChunk{}, false, fmt.Errorf(
					"anthropic: the input of %s is not a JSON object: %w",
					b.Name,
					err,
				)
			}
		}
		chunk.ToolCall = &proxias.LLMToolCall{
			ID:    b.ID,
			Name:  b.Name,
			Input: input,
		}
	default:
		return proxias.LLMChunk{}, false, nil
	}
	return chunk, true, nil
}

// mapStopReason maps why Claude stopped; it did not when it asks for tool
// calls.
func (m LLM) mapStopReason(stopReason anthropic.StopReason) proxias.StopReason {
	switch stopReason {
	case anthropic.StopReasonToolUse:
		return ""
	case anthropic.StopReasonMaxTokens:
		return proxias.StopReasonLength
	case anthropic.StopReasonRefusal:
		return proxias.StopReasonContentFilter
	}
	return proxias.StopReasonEndTurn
}

// mapMessages is the conversation as Claude's: consecutive messages of one
// role in one message, ending on a user turn as the API requires. The results
// of
// tools, and a system message after the first turn, are the user's (the latter
// tagged [system]). Without tools, the API refuses tool_use and tool_result
// blocks: tool calls and their results are left out. Thinking is given back
// only from the assistant turn whose tool calls the conversation ends by
// answering: Claude needs no other, and refuses a signature made in another
// call (under another system prompt, other tools, or other messages).
//
// The blocks of Claude's tool search are given back only while the request
// still has the search, each search only while it has every action it loaded:
// the API refuses the others.
func (m LLM) mapMessages(
	conversation []proxias.LLMMessage,
	hasTools bool,
	searchable map[string]bool,
) []anthropic.MessageParam {
	stale := staleSearches(conversation, searchable)
	var params []anthropic.MessageParam
	add := func(role anthropic.MessageParamRole, block anthropic.ContentBlockParamUnion) {
		last := len(params) - 1
		if last >= 0 && params[last].Role == role {
			params[last].Content = append(params[last].Content, block)
			return
		}
		params = append(params, anthropic.MessageParam{
			Role:    role,
			Content: []anthropic.ContentBlockParamUnion{block},
		})
	}
	// Without tools, no tool call is answered: no thinking is given back.
	first, end := 0, 0
	if hasTools {
		first, end = answeredTurn(conversation)
	}
	for i, message := range conversation {
		role := anthropic.MessageParamRoleUser
		if message.Role == proxias.LLMMessageRoleAssistant {
			role = anthropic.MessageParamRoleAssistant
		}
		for _, part := range message.Parts {
			switch {
			case part.Thinking != nil:
				if i < first || i >= end {
					// The API refuses thinking signed in another call.
					continue
				}
				if block, ok := newThinkingBlock(*part.Thinking); ok {
					add(role, block)
				}
			case len(part.Opaque) > 0:
				if searchable == nil || stale[searchIDOf(part.Opaque)] {
					continue
				}
				var block anthropic.ContentBlockParamUnion
				raw, ok := claudeBlockFrom(part.Opaque)
				if !ok || json.Unmarshal(raw, &block) != nil {
					continue // another adapter's block
				}
				add(role, block)
			case part.ToolCall != nil:
				if !hasTools {
					// The API refuses a tool_use block without tools.
					continue
				}
				input := part.ToolCall.Input
				if input == nil {
					input = map[string]any{}
				}
				add(role, anthropic.NewToolUseBlock(part.ToolCall.ID, input, part.ToolCall.Name))
			case part.ToolResult != nil:
				if !hasTools {
					// The API refuses a tool_result block without tools: its
					// files are the user's.
					for _, file := range part.ToolResult.Files {
						for _, block := range newFileBlocks(file) {
							add(role, block)
						}
					}
					continue
				}
				add(role, newToolResultBlock(*part.ToolResult))
			case part.File != nil:
				for _, block := range newFileBlocks(*part.File) {
					add(role, block)
				}
			case part.Text != "" && message.Role == proxias.LLMMessageRoleSystem:
				add(role, anthropic.NewTextBlock("[system] "+part.Text))
			case part.Text != "":
				add(role, anthropic.NewTextBlock(part.Text))
			}
		}
	}
	if len(params) == 0 {
		add(anthropic.MessageParamRoleUser, anthropic.NewTextBlock("(nothing happened yet)"))
	}
	if params[len(params)-1].Role != anthropic.MessageParamRoleUser {
		add(anthropic.MessageParamRoleUser, anthropic.NewTextBlock("[no new event]"))
	}
	return params
}

// newToolResultBlock returns a tool's result: its text, then its files.
func newToolResultBlock(result proxias.LLMToolResult) anthropic.ContentBlockParamUnion {
	block := anthropic.NewToolResultBlock(result.CallID, result.Content, false)
	for _, file := range result.Files {
		for _, fileBlock := range newFileBlocks(file) {
			var content anthropic.ToolResultBlockParamContentUnion
			switch {
			case fileBlock.OfImage != nil:
				content.OfImage = fileBlock.OfImage
			case fileBlock.OfDocument != nil:
				content.OfDocument = fileBlock.OfDocument
			default:
				content.OfText = fileBlock.OfText
			}
			block.OfToolResult.Content = append(block.OfToolResult.Content, content)
		}
	}
	return block
}

// newFileBlocks returns a file as Claude reads it, after its name: an image, a
// PDF document, text when its content reads as text (code, markup, data...),
// or only its name for any other file, which the Messages API has no block for.
func newFileBlocks(file proxias.File) []anthropic.ContentBlockParamUnion {
	named := fmt.Sprintf("[file %s, %s]", file.Name, file.MediaType)
	mediaType := sanitizeMediaType(file.MediaType)
	switch {
	case len(file.Content) == 0:
		// Nothing to read: the API refuses an empty image or document.
	case isImage(mediaType):
		return []anthropic.ContentBlockParamUnion{
			anthropic.NewTextBlock(named),
			anthropic.NewImageBlockBase64(mediaType, base64.StdEncoding.EncodeToString(file.Content)),
		}
	case mediaType == pdfMediaType:
		return []anthropic.ContentBlockParamUnion{
			anthropic.NewTextBlock(named),
			anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{
				Data: base64.StdEncoding.EncodeToString(file.Content),
			}),
		}
	case readsAsText(file.Content):
		return []anthropic.ContentBlockParamUnion{anthropic.NewTextBlock(named + "\n" + string(file.Content))}
	}
	return []anthropic.ContentBlockParamUnion{
		anthropic.NewTextBlock(fmt.Sprintf("[file %s, %s, which you cannot open for now]", file.Name, file.MediaType)),
	}
}

const pdfMediaType = "application/pdf"

// sanitizeMediaType returns a media type as Claude names it: lowercase, without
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

// isImage tells whether a file of the media type is an image Claude sees.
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

// answeredTurn is the messages, first to end (excluded), of the assistant turn
// whose tool calls the conversation ends by answering: none when it does not
// end on tool results.
func answeredTurn(conversation []proxias.LLMMessage) (int, int) {
	end := len(conversation)
	for end > 0 && hasToolResult(conversation[end-1]) {
		end--
	}
	if end == len(conversation) {
		return 0, 0
	}

	first := end
	for first > 0 && conversation[first-1].Role == proxias.LLMMessageRoleAssistant {
		first--
	}
	return first, end
}

// hasToolResult tells whether the message gives the result of a tool call.
func hasToolResult(message proxias.LLMMessage) bool {
	for _, part := range message.Parts {
		if part.ToolResult != nil {
			return true
		}
	}
	return false
}

// inputSchema is a JSON Schema of an object as a tool's input schema: an action
// without one takes no parameter.
func (m LLM) inputSchema(schema map[string]any) anthropic.ToolInputSchemaParam {
	param := anthropic.ToolInputSchemaParam{Properties: map[string]any{}}
	for key, value := range schema {
		switch key {
		case "type":
		case "properties":
			param.Properties = value
		case "required":
			switch required := value.(type) {
			case []string:
				param.Required = required
			case []any:
				for _, r := range required {
					param.Required = append(param.Required, fmt.Sprint(r))
				}
			}
		default:
			if param.ExtraFields == nil {
				param.ExtraFields = map[string]any{}
			}
			param.ExtraFields[key] = value
		}
	}
	return param
}
