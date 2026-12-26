import argparse
import atexit
import os
from pathlib import Path

from tensorrt_llm import LLM, SamplingParams

ATEXIT_SHUTDOWN_MARKER = "ATEXIT_SHUTDOWN_VERIFIED"


def _run_generation(llm: LLM, prompts: list[str],
                    sampling_params: SamplingParams) -> None:
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--atexit",
        action="store_true",
        help="Keep LLM live until interpreter exit to exercise atexit shutdown.",
    )
    args = parser.parse_args()

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    model_path = Path(os.environ.get("LLM_MODELS_ROOT")) / "Qwen3/Qwen3-0.6B"
    print(f'model_path: {model_path}')

    if args.atexit:
        # Register before LLM(...) so LIFO atexit order runs this check AFTER
        # LLM._shutdown_wrapper shuts down the live executor at interpreter exit.
        llm_ref = []

        def _verify_atexit_shutdown():
            assert llm_ref, "LLM instance was never constructed"
            instance = llm_ref[0]
            assert instance._executor is None, (
                "LLM._executor is still live after atexit; "
                "atexit shutdown hook did not shut down the executor")
            print(ATEXIT_SHUTDOWN_MARKER, flush=True)

        atexit.register(_verify_atexit_shutdown)

        llm = LLM(model=str(model_path))
        llm_ref.append(llm)
        _run_generation(llm, prompts, sampling_params)
        assert llm._executor is not None, (
            "LLM._executor was already shut down before interpreter exit")
    else:
        with LLM(model=str(model_path)) as llm:
            _run_generation(llm, prompts, sampling_params)
        assert llm._executor is None, (
            "LLM._executor was not shut down by context manager __exit__")
