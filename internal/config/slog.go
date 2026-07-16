package config

import (
	"context"
	"log/slog"
	"runtime/debug"
	"strconv"
	"strings"
)

// stacktraceHandler wraps an existing slog.Handler and adds a "stacktrace"
// attribute to every error-level record.
type stacktraceHandler struct {
	base slog.Handler
}

// NewStacktraceHandler returns a handler that appends Go stack traces to
// all ErrorLevel log records on top of the provided base handler.
func NewStacktraceHandler(base slog.Handler) slog.Handler {
	return &stacktraceHandler{base: base}
}

func (h *stacktraceHandler) Enabled(ctx context.Context, level slog.Level) bool {
	return h.base.Enabled(ctx, level)
}

func (h *stacktraceHandler) Handle(_ context.Context, r slog.Record) error {
	if r.Level == slog.LevelError {
		r.AddAttrs(slog.String("stacktrace", strings.TrimSpace(string(debug.Stack()))))
	}
	return h.base.Handle(context.Background(), r)
}

func (h *stacktraceHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &stacktraceHandler{base: h.base.WithAttrs(attrs)}
}

func (h *stacktraceHandler) WithGroup(name string) slog.Handler {
	return &stacktraceHandler{base: h.base.WithGroup(name)}
}

const MaxBodyLogLen = 2 * 1024 // ~2 KB truncation limit for logged bodies

// TruncateBody returns body if its length fits within MaxBodyLogLen; otherwise
// it returns the first MaxBodyLogLen bytes followed by a truncated marker.
func TruncateBody(body []byte) string {
	if len(body) <= MaxBodyLogLen {
		return string(body)
	}
	return string(body[:MaxBodyLogLen]) + "\n[... truncated, " + strconv.Itoa(len(body)) + " bytes total]"
}
