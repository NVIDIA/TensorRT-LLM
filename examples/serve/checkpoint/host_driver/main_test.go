// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ai-dynamo/snapshot/agent/internal/executor"
	specs "github.com/opencontainers/runtime-spec/specs-go"
)

func TestFailureKind(t *testing.T) {
	private := errors.New("private diagnostic")
	for _, tc := range []struct {
		err  error
		want string
	}{
		{private, "host_operation"},
		{errors.Join(private, context.DeadlineExceeded), "deadline"},
		{errors.Join(private, executor.NewRestoreCleanupError(private)), "restore_cleanup"},
	} {
		if got := failureKind(tc.err); got != tc.want {
			t.Fatalf("got %q, want %q", got, tc.want)
		}
	}
}

func validRequest() request {
	return request{Operation: "capture", Attempt: strings.Repeat("a", 32), Artifact: strings.Repeat("b", 32),
		Container: strings.Repeat("c", 64), Image: "sha256:" + strings.Repeat("d", 64),
		Containerd: "/run/docker/containerd/containerd.sock", TimeoutSeconds: 60, DeadlineMonotonic: 100.5}
}

func TestResolveImageUsesOnlyTheVerifiedContainer(t *testing.T) {
	req := validRequest()
	rt := &dockerRuntime{request: req}
	if _, err := rt.ResolveContainerImageID(context.Background(), req.Container); err == nil {
		t.Fatal("unverified image accepted")
	}
	rt.verifiedImage = req.Image
	if got, err := rt.ResolveContainerImageID(context.Background(), req.Container); err != nil || got != req.Image {
		t.Fatalf("image: %q, %v", got, err)
	}
	if _, err := rt.ResolveContainerImageID(context.Background(), strings.Repeat("f", 64)); err == nil {
		t.Fatal("image accepted for a different container")
	}
}

func TestBrokerOutcomeTracksOnlyTheExecutor(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want string
	}{
		{"success", nil, "committed"},
		{"failed", errors.New("executor failed"), "unknown"},
		{"restore cleanup", executor.NewRestoreCleanupError(errors.New("cleanup failed")), "unknown"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			report := map[string]any{"broker_outcome": "not_started"}
			value, err := trackedBrokerCall(report, func() (int, error) {
				if report["broker_outcome"] != "unknown" {
					t.Fatal("unconfirmed broker work classified as safe")
				}
				return 42, tc.err
			})
			if value != 42 || err != tc.err || report["broker_outcome"] != tc.want {
				t.Fatalf("result %d, %v; outcome %v", value, err, report["broker_outcome"])
			}
		})
	}
}

func TestRequestValidation(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*request)
	}{
		{"operation", func(r *request) { r.Operation = "exec" }},
		{"attempt", func(r *request) { r.Attempt = "../../other" }},
		{"artifact", func(r *request) { r.Artifact = "" }},
		{"container", func(r *request) { r.Container = "name" }},
		{"image", func(r *request) { r.Image = "latest" }},
		{"socket", func(r *request) { r.Containerd = "/tmp/untrusted.sock" }},
		{"timeout", func(r *request) { r.TimeoutSeconds = 0 }},
		{"unbounded", func(r *request) { r.TimeoutSeconds = 7201 }},
		{"missing deadline", func(r *request) { r.DeadlineMonotonic = 0 }},
		{"negative deadline", func(r *request) { r.DeadlineMonotonic = -1 }},
		{"NaN deadline", func(r *request) { r.DeadlineMonotonic = math.NaN() }},
		{"infinite deadline", func(r *request) { r.DeadlineMonotonic = math.Inf(1) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := validRequest()
			tc.change(&r)
			if r.validate() == nil {
				t.Fatal("invalid request accepted")
			}
		})
	}
	if err := validRequest().validate(); err != nil {
		t.Fatal(err)
	}
}

type redirectTransport struct{ target string }

func (r redirectTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req.URL.Scheme = "http"
	req.URL.Host = strings.TrimPrefix(r.target, "http://")
	return http.DefaultTransport.RoundTrip(req)
}

func TestInspectionOwnershipAndIsolation(t *testing.T) {
	for _, field := range []string{"valid", "id", "image", "label", "network", "pid", "privileged", "restart"} {
		t.Run(field, func(t *testing.T) {
			r := validRequest()
			info := containerInfo{ID: r.Container, Image: r.Image}
			info.Config.Labels = map[string]string{attemptLabel: r.Attempt}
			info.HostConfig.NetworkMode = "none"
			info.HostConfig.RestartPolicy.Name = "no"
			switch field {
			case "id":
				info.ID = strings.Repeat("e", 64)
			case "image":
				info.Image = "sha256:" + strings.Repeat("e", 64)
			case "label":
				info.Config.Labels[attemptLabel] = "other"
			case "network":
				info.HostConfig.NetworkMode = "host"
			case "pid":
				info.HostConfig.PidMode = "host"
			case "privileged":
				info.HostConfig.Privileged = true
			case "restart":
				info.HostConfig.RestartPolicy.Name = "always"
			}
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Method != "GET" || req.URL.Path != "/containers/"+r.Container+"/json" {
					t.Error("unexpected Docker API request")
				}
				if err := json.NewEncoder(w).Encode(info); err != nil {
					t.Error(err)
				}
			}))
			defer server.Close()
			runtime := dockerRuntime{request: r, http: &http.Client{Transport: redirectTransport{server.URL}}}
			_, err := runtime.inspect(context.Background(), r.Container)
			if (err == nil) != (field == "valid") {
				t.Fatalf("inspection error = %v", err)
			}
			if _, err := runtime.inspect(context.Background(), "other"); err == nil {
				t.Fatal("unowned target accepted")
			}
		})
	}
}

func TestConfiguration(t *testing.T) {
	if err := configuration(60).Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestTargetIsSingleUse(t *testing.T) {
	root := filepath.Join(t.TempDir(), "attempts")
	ctx := context.Background()
	now := time.Now()
	deadline := operationDeadline{now.Add(time.Minute), func() time.Time { return now }}
	var timeout int
	err := deadline.start(ctx, func() error {
		err := claimTarget(ctx, deadline, root, "container")
		now = deadline.end
		return err
	}, &timeout, func() error {
		t.Fatal("dispatched after claim exhausted deadline")
		return nil
	})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expired claim: %v", err)
	}
	deadline.end = now.Add(time.Minute)
	if err := claimTarget(ctx, deadline, root, "container"); !errors.Is(err, fs.ErrExist) {
		t.Fatalf("expected target to remain consumed: %v", err)
	}
	if err := claimTarget(ctx, deadline, root, "fresh-container"); err != nil {
		t.Fatal(err)
	}
}

type transportFunc func(*http.Request) (*http.Response, error)

func (f transportFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestExpiredInspectionDoesNotDispatchKill(t *testing.T) {
	req := validRequest()
	info := containerInfo{ID: req.Container, Image: req.Image}
	info.Config.Labels = map[string]string{attemptLabel: req.Attempt}
	info.HostConfig.NetworkMode, info.HostConfig.RestartPolicy.Name = "none", "no"
	info.State.Running = true
	body, err := json.Marshal(info)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	d := operationDeadline{now.Add(time.Minute), func() time.Time { return now }}
	calls := 0
	rt := dockerRuntime{request: req, deadline: d, http: &http.Client{Transport: transportFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Method != http.MethodGet {
			t.Fatalf("late mutation: %s", r.Method)
		}
		now = d.end
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(string(body)))}, nil
	})}}
	if err := rt.TerminateContainer(context.Background(), req.Container); !errors.Is(err, context.DeadlineExceeded) || calls != 1 {
		t.Fatalf("termination after deadline: calls=%d err=%v", calls, err)
	}
}

func TestRestoreCannotTerminateTargetOnUnconfirmedBrokerCleanup(t *testing.T) {
	req := validRequest()
	req.Operation = "restore"
	rt := dockerRuntime{request: req, http: &http.Client{Transport: transportFunc(func(*http.Request) (*http.Response, error) {
		t.Fatal("restore attempted to contact the daemon for target termination")
		return nil, nil
	})}}
	if rt.TerminateContainer(context.Background(), req.Container) == nil {
		t.Fatal("restore termination without independent broker evidence was accepted")
	}
}

func TestSeccompBlocksIOUring(t *testing.T) {
	for _, tc := range []struct {
		name   string
		policy *specs.LinuxSeccomp
		valid  bool
	}{
		{"absent", nil, false},
		{"allow-all", &specs.LinuxSeccomp{DefaultAction: specs.ActAllow}, false},
		{"deny-all", &specs.LinuxSeccomp{DefaultAction: specs.ActErrno}, true},
		{"allow-one", &specs.LinuxSeccomp{DefaultAction: specs.ActErrno, Syscalls: []specs.LinuxSyscall{{Names: []string{"io_uring_setup"}, Action: specs.ActAllow}}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateSeccomp(&specs.Spec{Linux: &specs.Linux{Seccomp: tc.policy}})
			if (err == nil) != tc.valid {
				t.Fatalf("got %v", err)
			}
		})
	}
}
