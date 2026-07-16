package config

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"testing"
)

func TestTruncateBody_FitsExactly(t *testing.T) {
	body := make([]byte, MaxBodyLogLen)
	for i := range body {
		body[i] = 'A'
	}
	got := TruncateBody(body)
	if got != string(body) {
		t.Errorf("TruncateBody(%d bytes) returned a different string", len(body))
	}
}

func TestTruncateBody_ExceedsLimit(t *testing.T) {
	body := make([]byte, MaxBodyLogLen+500)
	for i := range body {
		body[i] = 'A'
	}
	got := TruncateBody(body)
	if !strings.Contains(got, "... truncated") {
		t.Error("TruncateBody should contain truncation marker for oversized input")
	}
	if !strings.Contains(got, "2548 bytes total") {
		t.Errorf("TruncateBody should report correct byte count, got: %s", got[len(got)-20:])
	}
}

func TestTruncateBody_Empty(t *testing.T) {
	got := TruncateBody(nil)
	if got != "" {
		t.Errorf("TruncateBody(nil) = %q, want empty string", got)
	}
}

func TestTruncateBody_OneByteOver(t *testing.T) {
	body := make([]byte, MaxBodyLogLen+1)
	got := TruncateBody(body)
	if !strings.Contains(got, "... truncated") {
		t.Error("TruncateBody should truncate when one byte over limit")
	}
	if !strings.Contains(got, "2049 bytes total") {
		t.Errorf("TruncateBody should report 2049 bytes total, got: %s", got[len(got)-20:])
	}
}

func TestStacktraceHandler_ErrorLevelIncludesStackTrace(t *testing.T) {
	var buf bytes.Buffer
	base := slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelInfo})
	wrapped := NewStacktraceHandler(base)

	rec := slog.Record{}
	rec.Level = slog.LevelError
	rec.Message = "something failed"
	if err := wrapped.Handle(context.Background(), rec); err != nil {
		t.Fatalf("Handle returned error: %v", err)
	}

	output := buf.String()
	if !strings.Contains(output, "stacktrace") {
		t.Error("error-level log should contain 'stacktrace' attribute")
	}
	if !strings.Contains(output, "goroutine ") {
		t.Error("stack trace should contain 'goroutine ' marker")
	}
}

func TestStacktraceHandler_InfoLevelNoStackTrace(t *testing.T) {
	var buf bytes.Buffer
	base := slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelInfo})
	wrapped := NewStacktraceHandler(base)

	rec := slog.Record{}
	rec.Level = slog.LevelInfo
	rec.Message = "just info"
	if err := wrapped.Handle(context.Background(), rec); err != nil {
		t.Fatalf("Handle returned error: %v", err)
	}

	output := buf.String()
	if strings.Contains(output, "stacktrace") {
		t.Error("info-level log should not contain 'stacktrace' attribute")
	}
}

func TestStacktraceHandler_WarnLevelNoStackTrace(t *testing.T) {
	var buf bytes.Buffer
	base := slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelInfo})
	wrapped := NewStacktraceHandler(base)

	rec := slog.Record{}
	rec.Level = slog.LevelWarn
	rec.Message = "a warning"
	if err := wrapped.Handle(context.Background(), rec); err != nil {
		t.Fatalf("Handle returned error: %v", err)
	}

	output := buf.String()
	if strings.Contains(output, "stacktrace") {
		t.Error("warn-level log should not contain 'stacktrace' attribute")
	}
}

func TestStacktraceHandler_WithAttrs_PreservesTraceOnErrors(t *testing.T) {
	var buf bytes.Buffer
	base := slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelInfo})
	wrapped := NewStacktraceHandler(base)

	attrs := []slog.Attr{slog.String("key", "value")}
	wrapped = wrapped.WithAttrs(attrs)

	rec := slog.Record{}
	rec.Level = slog.LevelError
	rec.Message = "error with attrs"
	if err := wrapped.Handle(context.Background(), rec); err != nil {
		t.Fatalf("Handle returned error: %v", err)
	}

	output := buf.String()
	if !strings.Contains(output, "stacktrace") {
		t.Error("error-level log should contain 'stacktrace' attribute after WithAttrs")
	}
	if !strings.Contains(output, "key") || !strings.Contains(output, "value") {
		t.Error("error-level log should preserve original attributes")
	}
}

func TestStacktraceHandler_WrapExisting(t *testing.T) {
	var buf bytes.Buffer
	base := slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelInfo})
	wrapped := NewStacktraceHandler(base)

	// Verify Enabled delegates correctly. Info-level handler allows Info and above.
	if !wrapped.Enabled(context.Background(), slog.LevelInfo) {
		t.Error("Enabled should return true for Info when base is set to Info")
	}
	if wrapped.Enabled(context.Background(), slog.LevelDebug) {
		t.Error("Enabled should return false for Debug when base is set to Info")
	}

	// Verify WithGroup delegates correctly.
	grouped := wrapped.WithGroup("mygroup")
	if grouped == nil {
		t.Fatal("WithGroup returned nil")
	}
}
