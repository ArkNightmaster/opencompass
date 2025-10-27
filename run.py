import os
import multiprocessing as mp

if __name__ == '__main__':
    # Ensure CUDA is not initialized in parent; use spawn to create fresh workers
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    mp.set_start_method('spawn', force=True)

    from opencompass.cli.main import main
    main()
