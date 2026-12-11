# v5.3 points on this branch

The v5.3 VR AgentX points were served from the `examples/musespark_open/vr_sm107/v4` env layers on the v5.3 lever
table. This branch resolves levers from the
feature branch's one-table format, whose defaults turn on some levers v5.3 left off. The `*.env` files here are the
explicit `=off` knobs that restore v5.3's lever set per role and max batch size (windowed drafter arena):

| file | v5.3 servers |
|---|---|
| ctx_tep4_mbs32.env | the context servers of every point |
| gen_tep8_mbs2-3-4.env | TEP8 generation, max batch 2-4 |
| gen_tep8_mbs8.env | TEP8 generation, max batch 8 |
| gen_tep8_mbs16.env | TEP8 generation, max batch 16 |
| gen_tep8_mbs32.env | TEP8 generation, max batch 32 |

`ctx_tep4_mbs32.env` also sets `TRTLLM_SCHED_SPF_ORDER=v53_store_aged`: with `TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1`
the scheduler then ranks pending context requests with v5.3's store-aware, pass-aged order instead of the feature
branch's aging-factor order (the default). Every file also sets `TRTLLM_DISAGG_RELEASE_DEPARTED_FAILED_SEND=1`:
v5.3 served with a disaggregated-serving fix that terminates a request whose context send failed after it
left the active list; on this branch that is opt-in (default off). One behaviour has no knob and is not restored:
the replicated-embedding shard alias (always on; same bits).
