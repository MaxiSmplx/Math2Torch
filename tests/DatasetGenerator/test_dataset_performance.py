from time import perf_counter

import pytest

from Math2Torch.DatasetGenerator import DatasetGenerator


@pytest.mark.parametrize("num_samples, max_depth", [
    (1_000, 3),
    (10_000, 3),
    (100_000, 3),
    (100_000, 4),
    (1_000_000, 4),
    (1_000_000, 5),
])
def test_dataset_performance(num_samples, max_depth):
    generator = DatasetGenerator(
        random_seed=42
    )

    # Dataset Generation
    start = perf_counter()

    dataset = generator.generate_dataset(
        num_samples=num_samples,
        max_depth=max_depth
    )

    generation_time = perf_counter() - start

    # Dataset Rendering
    start = perf_counter()

    df = generator.render_dataset(dataset)

    rendering_time = perf_counter() - start

    # Statistics
    total_time = generation_time + rendering_time

    memory_mb = df.memory_usage(deep=True).sum() / 1024**2

    print(
        f"\nDataset size:          {num_samples:,}"
        f"\nMaximum depth:         {max_depth}"
        f"\nGeneration time:       {generation_time:.4f} s"
        f"\nRendering time:        {rendering_time:.4f} s"
        f"\nTotal time:            {total_time:.4f} s"
        f"\nGeneration throughput: {num_samples / generation_time:,.0f} samples/s"
        f"\nRendering throughput:  {num_samples / rendering_time:,.0f} samples/s"
        f"\nTotal throughput:      {num_samples / total_time:,.0f} samples/s"
        f"\nDataFrame memory:      {memory_mb:.2f} MiB"
    )

    assert len(dataset) == num_samples
    assert len(df) == num_samples