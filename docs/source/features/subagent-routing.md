# Sub-agent Routing

Sub-agent routing lets a sub-agent reuse its parent's placement when conversation-aware
affinity routing is enabled. Co-locating their requests on the same context instance and
attention data-parallel (ADP) rank improves the opportunity to reuse shared prompt prefixes.
Each agent retains its own conversation ID for KV-cache and conversation management,
which track a linear history per conversation.

## Configuration

Add the following settings to an existing [disaggregated serving](disagg-serving.md)
configuration. Merge the router settings into the corresponding server sections:

```yaml
conversation_affinity_header_for_subagents: X-Dynamo-Parent-Session-ID
subagent_affinity_scope: context
internal_request_auth_key: <shared-secret>

context_servers:
  router:
    type: conversation
```

The feature is opt-in: leaving `conversation_affinity_header_for_subagents` unset
preserves ordinary conversation routing. Choose a dedicated parent-session header
supplied by your agent gateway, separate from the headers identifying each agent's
own conversation.

Set the same `internal_request_auth_key` on the edge and its context/generation
workers. A combined disaggregated launch propagates this key to its workers;
independently launched workers need it in their own configuration. Forwarding
sub-agent affinity requires this key, even while KV-transfer authentication still
permits a missing key with a transitional warning. The edge rejects an affinity
configuration without an internal key at startup.

Workers may omit `--server_role`: when no role is configured, affinity
validation infers context or generation from `disaggregated_params.request_type`.
The inferred role selects the signature to verify; a valid signature is still
required. An explicitly configured role takes precedence.

On the context workers, enable conversation affinity in your existing attention-DP
configuration:

```yaml
enable_attention_dp: true
attention_dp_config:
  kv_cache_routing_conversation_affinity: true
```

For token-aware placement, add
`kv_cache_routing_new_conv_placement: least_tokens` under `attention_dp_config`.
This chooses an eligible ADP rank with the lowest active prompt-token load,
including input tokens of requests assigned in the current batch. The default
is `round_robin`; `least_queued` uses active-request counts. `least_prefill`
balances the prefill still to compute instead of prompt length: a later turn
of a conversation counts only the tokens appended since its previous prompt,
which the pinned rank already caches, so multi-turn traffic with long cached
histories does not make a rank look busy. Existing conversation affinity still
applies.

By default a later turn whose rank is at its active-request limit overflows to
another rank, where its prefix is not cached. Under saturation that turns cached
turns into full prefills. `kv_cache_routing_strict_conversation_affinity: true`
keeps such a turn queued, in arrival order, until its rank has a slot; requests
behind it are still admitted. `kv_cache_routing_strict_affinity_max_wait_iters`
bounds that wait in scheduler iterations (0, the default, waits without limit).

With KV cache manager V2 and chunked prefill, the router can also keep long
uncached prefills from holding the token budget while short turns wait. It
estimates each turn's uncached prefill: the tokens added since the
conversation's previous prompt, or the whole prompt for a first turn. The
environment variable `TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS` schedules a request
estimated above that many tokens after the other context requests of each
iteration, and `TLLM_V2_CTX_DEMOTE_MAX_ITERS` bounds how many consecutive
iterations a request is demoted before it keeps its arrival order (0, the
default, means no limit). This bounds reordering, not admission under KV pressure.
An older request may still wait for partially computed prompts to finish. While
it waits for space, younger first chunks in the same locality domain cannot
keep replacing those prompts. Both settings default to off. On a disaggregated context server
without attention DP, a request without the router's estimate is measured by the
scheduler's prefix-reuse probe once while it waits and demoted when more than
the threshold is uncached. `scheduler_config.context_demote_no_walk: true` skips
that probe for a request whose conversation's earlier prompt, as the scheduler
recorded it, already proves it short. The scheduler verifies the remaining work
when it prepares the request. This optimization requires FCFS order, independent
ranks and dense full attention with zero reuse backoff. Sliding windows, sparse
offload, recurrent snapshots, shared draft blocks and draft lookahead use live probes.

On a context server, set `kv_cache_config.context_prefetch_blocks` to bound the
number of unclaimed blocks the host helper can prefetch to the GPU. This needs
V2 block reuse, a lower cache tier, the overlap scheduler and independent ranks
without pipeline parallelism. Compiled forwards (`torch.compile`) disable prefetch
and candidate selection. With FCFS and chunked long-prefill demotion,
`scheduler_config.context_prefetch_hold: true` limits background GPU-tier
prefetches to waiting first chunks that the next pass is expected to admit,
without reordering arrivals.

Use `/v1/chat/completions` for both instance and ADP-rank affinity. The
`/v1/completions` endpoint supports instance affinity only.

## Active KV placement

The conversation router can estimate how many prompt tokens each worker still
holds. Set these options directly in the router mapping for the desired role.

```yaml
context_servers:
  router:
    type: conversation
    active_kv_ttl_s: 60
    active_kv_inflight_weight: 0.5
```

`active_kv_ttl_s` sets the maximum idle time in seconds since the last placement.
Its default of `0` disables tracking. Both options accept finite nonnegative
numbers. Sticky sessions keep their worker, and qualifying prefix matches
keep their priority. When the router needs a least-loaded worker, it chooses
the lowest score. The score adds normalized resident tokens to normalized
in-flight requests multiplied by `active_kv_inflight_weight` (default `0.5`).
Each count is divided by its average across eligible workers, with a minimum
divisor of one. A weight of zero uses only the resident token estimate.

Each child contributes its own resident tokens even when it follows a parent.
A shorter turn on the same worker retains the previous peak until the entry
expires. A failed turn does not contribute to that peak.

The router keeps up to `max_sessions` sessions (default `100000`). Evicting
the least recently used session also drops the resident token estimates of
conversations last routed through it, including children pinned to a parent.
Setting `max_sessions` to `0` disables resident token tracking. In-flight
requests still count toward the score when `active_kv_ttl_s` is positive.

For requests without a conversation or routing ID, a standalone router uses
the session found by prefix matching or creates an implicit session. The
coordinator counts each anonymous request separately and keeps up to
`max_sessions` such entries. It drops the oldest anonymous entry at capacity
without evicting a named session.

## Request headers

Send a stable, distinct `x-session-id` for each agent. On sub-agent requests, also
send the configured parent header with the parent's conversation ID. Main-agent
requests carry their own session ID only. An explicit body
`conversation_params.conversation_id` takes precedence over session headers.

For example, with `X-Dynamo-Parent-Session-ID` configured:

| Request | `x-session-id` | `X-Dynamo-Parent-Session-ID` | Context routing key | Conversation ID |
| --- | --- | --- | --- | --- |
| Parent | `parent-1` | Omitted | `parent-1` | `parent-1` |
| Sub-agent A | `child-a` | `parent-1` | `parent-1` | `child-a` |
| Sub-agent B | `child-b` | `parent-1` | `parent-1` | `child-b` |

Keep these headers stable across each sub-agent's turns. This feature supports
one level of sub-agents; nested sub-agent routing is not supported.

## Routing scope

`subagent_affinity_scope` controls which fleets use the parent routing key:

| Scope | Context fleet | Generation fleet |
| --- | --- | --- |
| `context` (default) | Parent affinity | Child's own conversation routing |
| `both` | Parent affinity | Parent affinity |

The default scope targets shared prefill cache reuse while allowing children to
spread across generation workers. To use `both`, configure the generation fleet
with `router.type: conversation` and enable conversation-aware ADP affinity on its
workers as well. Use `context` scope with conditional disaggregation, which requires
a KV-cache-aware generation router.

Placement follows the existing conversation routers' behavior. Affinity is best
effort: affinity bindings can be evicted, and by default a request whose home ADP
rank has no free request slot overflows at once to another rank chosen by
`kv_cache_routing_new_conv_placement`. Cache reuse depends on matching prompt
prefixes and cache availability.

To trade queueing delay for reuse on the home rank, set
`attention_dp_config.kv_cache_routing_home_wait_rounds` (prototype; requires
`kv_cache_routing_conversation_affinity: true`). A returning conversation (or a
sub-agent routed by its parent's key) whose home rank is full then stays in the
waiting queue until a slot frees there, for up to that many scheduling rounds in
which another rank had room. After that it overflows as above; its conversation
stays bound to the home rank. While it waits, later requests can be admitted
ahead of it. With `scheduler_config.waiting_queue_policy: priority`, later
requests of the same priority can take any rank, and lower-priority requests
can take other ranks but not the held request's home rank, so each rank still
admits in priority order. It cannot be combined with
`kv_cache_routing_strict_conversation_affinity`.

## Gateway trust boundary

The parent-session header is routing input, not proof of a parent-child relationship.
TensorRT-LLM does not authenticate that relationship: a client that can set the
configured header can request affinity to another session's instance and ADP rank.

Deployments accepting untrusted requests should place a gateway before
`trtllm-serve`. The gateway should prune client-supplied copies of the configured
parent-session header and the internal `x-trtllm-subagent-affinity-id` and
`x-trtllm-subagent-affinity-auth` headers,
then set the parent-session header only for authorized sub-agent requests.
Keep worker endpoints behind this trusted boundary as well. Each agent's own
session ID should continue to identify its independent conversation.

## How it works

The disagg edge reads the configured parent header into an internal routing key.
The conversation router uses that key to select the parent's instance, and the HTTP
client forwards it as `x-trtllm-subagent-affinity-id` with a separate HMAC signature
in `x-trtllm-subagent-affinity-auth`. Context/generation workers validate the
signature before placing the key in `SchedulingParams.subagent_affinity_id` for
the conversation-aware ADP router. The signature binds the hint to the worker
role, model, child's conversation ID, request type, and disaggregated request ID.
Ordinary aggregated requests with neither a configured worker role nor a
context/generation request type ignore the affinity header and retain ordinary
conversation routing. Worker requests carrying unsigned or invalid affinity are
rejected, including requests sent to workers without an explicit role.

The child's conversation ID continues to identify its own history throughout this
path. The internal affinity field is excluded from the serialized request body;
older workers can ignore the new header during a rolling deployment.
Upgrade edges before workers: upgraded workers reject affinity headers from
older edges that do not sign them. The existing KV-transfer authentication
signature remains unchanged.
