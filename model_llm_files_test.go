package proxias_test

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/morebec/proxias"
)

// mockFileReader reads the contents of the map by file ID, nil for an ID it
// does not hold, or fails with err.
func mockFileReader(contents map[string][]byte, err error) proxias.FileReader {
	return proxias.FileReaderFunc(func(_ context.Context, file proxias.FileRef) ([]byte, error) {
		if err != nil {
			return nil, err
		}
		return contents[file.ID], nil
	})
}

// someFileRequest is a request with a file in a user's message and another in
// an action's result, neither read.
func someFileRequest() proxias.LLMRequest {
	return proxias.LLMRequest{
		Messages: []proxias.LLMMessage{
			{
				Role: proxias.LLMMessageRoleUser,
				Parts: []proxias.LLMPart{
					{Text: "Here is the quote."},
					{File: &proxias.File{FileRef: proxias.FileRef{ID: "f1", Name: "quote.pdf", MediaType: "application/pdf"}}},
				},
			},
			{
				Role: proxias.LLMMessageRoleTool,
				Parts: []proxias.LLMPart{
					{
						ToolResult: &proxias.LLMToolResult{
							CallID:  "call-1",
							Content: "photo.png is shown after this result.",
							Files:   []proxias.File{{FileRef: proxias.FileRef{ID: "f2", Name: "photo.png", MediaType: "image/png"}}},
						},
					},
				},
			},
		},
	}
}

func TestFileReadingLLMComplete(t *testing.T) {
	type expect struct {
		quote []byte
		photo []byte
		err   assert.ErrorAssertionFunc
	}
	tests := []struct {
		name  string
		given proxias.FileReader
		then  expect
	}{
		{
			name:  "canonical",
			given: mockFileReader(map[string][]byte{"f1": []byte("pdf"), "f2": []byte("png")}, nil),
			then: expect{
				quote: []byte("pdf"),
				photo: []byte("png"),
				err:   assert.NoError,
			},
		},
		{
			name:  "GIVEN a file the reader no longer holds THEN it is sent unread",
			given: mockFileReader(map[string][]byte{"f2": []byte("png")}, nil),
			then: expect{
				quote: nil,
				photo: []byte("png"),
				err:   assert.NoError,
			},
		},
		{
			name:  "GIVEN a reader that fails THEN the request fails and the model is not asked",
			given: mockFileReader(nil, errors.New("disk failed")),
			then: expect{
				err: assert.Error,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			next := &scriptedLLM{answers: []string{"Done."}}
			llm := proxias.NewFileReadingLLM(next, tt.given)
			req := someFileRequest()

			var err error
			for _, chunkErr := range llm.Complete(context.Background(), req) {
				if chunkErr != nil {
					err = chunkErr
				}
			}

			tt.then.err(t, err)
			assert.Equal(t, someFileRequest(), req, "the caller's request is not changed")
			if err != nil {
				assert.Empty(t, next.asked)
				return
			}
			require.Len(t, next.asked, 1)
			asked := next.asked[0].Messages
			assert.Equal(t, tt.then.quote, asked[0].Parts[1].File.Content)
			assert.Equal(t, tt.then.photo, asked[1].Parts[0].ToolResult.Files[0].Content)
		})
	}
}
