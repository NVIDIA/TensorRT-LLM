How to generate `nvshmem_fast_build.patch`?

1. Build the project without applying the `nvshmem_fast_build.patch`.
2. Link NVSHMEM to DeepEP with one NVSHMEM object file omitted.
3. Repeat step 2 until no more object files can be omitted.
4. Remove the unused files from NVSHMEM's `CMakelists.txt`, and save the differences as `nvshmem_fast_build.patch`.

The script `strip_nvshmem_helper.py` automatically performs steps 2 and 3.

## `nvshmem_ibgda_device_enum.patch`

Fixes the >16-HCA `ibgda_state->devices` heap overflow in DeepEP's pinned
NVSHMEM 3.2.5 by sizing `ibgda_state->devices` from `num_devices` (matching
upstream NVSHMEM 3.8.0; NVSHMEM 3.3.9 release notes also report fixing >16-HCA
crashes while 3.4.5 still allocated `MAX_NUM_HCAS` entries). Also clamps
`phys_port_cnt` to `MAX_NUM_PORTS` (4), grows `dev_ids`/`port_ids` dynamically
past `MAX_NUM_PES_PER_NODE` (32), and releases enumeration resources on init
failure and finalize (continuing cleanup across remaining independent devices if
an `ibv_dealloc_pd` call fails while deliberately keeping that failed PD's
device context open and propagating the error).

Applied after DeepEP's `third-party/nvshmem.patch` and
`nvshmem_fast_build.patch`. Before removing this patch during a future NVSHMEM
upgrade, confirm the target NVSHMEM release dynamically allocates
`ibgda_state->devices` and reconcile its port-storage, PE-mapping-limit, and
finalize-error behavior with `tests/unittest/_torch/moe/communication/test_nvshmem_ibgda_device_enum.py`.
