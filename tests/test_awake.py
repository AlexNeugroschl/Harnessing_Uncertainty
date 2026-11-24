import pytest

from run_benchmarks import system_awake


@pytest.mark.parametrize("failure", [False, True])
def test_sleep_inhibition_restores_previous_state_even_when_job_fails(failure):
    class Kernel:
        calls = []
        def SetThreadExecutionState(self, value):
            self.calls.append(value)
            return 0x80000000
    kernel = Kernel()
    def job():
        with system_awake(kernel):
            assert kernel.calls == [0x80000001]
            if failure:
                raise RuntimeError("job failed")
    if failure:
        with pytest.raises(RuntimeError, match="job failed"):
            job()
    else:
        job()
    assert kernel.calls == [0x80000001, 0x80000000]
