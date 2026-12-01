package proxias

import (
	"context"
	"fmt"
	"iter"
)

// FileReader reads the content of the files events hold by reference.
type FileReader interface {
	// ReadFile returns the content of the file, nil when it can no longer be
	// read (the model is then told it cannot open it); an error fails the
	// request.
	ReadFile(ctx context.Context, file FileRef) ([]byte, error)
}

// FileReaderFunc is a function as a FileReader.
type FileReaderFunc func(ctx context.Context, file FileRef) ([]byte, error)

// ReadFile calls f.
func (f FileReaderFunc) ReadFile(ctx context.Context, file FileRef) ([]byte, error) {
	return f(ctx, file)
}

// NewFileReadingLLM returns an LLM that reads the content of the files of a
// request with the reader, then asks next: events hold files by reference
// only, and their content is read only to be sent to the model.
func NewFileReadingLLM(next LLM, reader FileReader) LLM {
	return fileReadingLLM{next: next, reader: reader}
}

type fileReadingLLM struct {
	next   LLM
	reader FileReader
}

func (m fileReadingLLM) Complete(ctx context.Context, req LLMRequest) iter.Seq2[LLMChunk, error] {
	read, err := m.readFiles(ctx, req)
	if err != nil {
		return func(yield func(LLMChunk, error) bool) {
			yield(LLMChunk{}, err)
		}
	}
	return m.next.Complete(ctx, read)
}

// readFiles returns a copy of the request whose files hold their content. The
// request's messages are shared with the caller, so they are replaced, never
// changed in place.
func (m fileReadingLLM) readFiles(ctx context.Context, req LLMRequest) (LLMRequest, error) {
	messages := make([]LLMMessage, 0, len(req.Messages))
	for _, message := range req.Messages {
		parts := make([]LLMPart, 0, len(message.Parts))
		for _, part := range message.Parts {
			read, err := m.readPart(ctx, part)
			if err != nil {
				return LLMRequest{}, err
			}
			parts = append(parts, read)
		}
		message.Parts = parts
		messages = append(messages, message)
	}
	req.Messages = messages
	return req, nil
}

func (m fileReadingLLM) readPart(ctx context.Context, part LLMPart) (LLMPart, error) {
	if part.File != nil {
		file, err := m.readFile(ctx, *part.File)
		if err != nil {
			return LLMPart{}, err
		}
		part.File = &file
	}
	if part.ToolResult != nil && len(part.ToolResult.Files) > 0 {
		result := *part.ToolResult
		files := make([]File, 0, len(result.Files))
		for _, file := range result.Files {
			read, err := m.readFile(ctx, file)
			if err != nil {
				return LLMPart{}, err
			}
			files = append(files, read)
		}
		result.Files = files
		part.ToolResult = &result
	}
	return part, nil
}

func (m fileReadingLLM) readFile(ctx context.Context, file File) (File, error) {
	if file.Content != nil {
		return file, nil
	}
	content, err := m.reader.ReadFile(ctx, file.FileRef)
	if err != nil {
		return File{}, fmt.Errorf("read file %s: %w", file.Name, err)
	}
	file.Content = content
	return file, nil
}
