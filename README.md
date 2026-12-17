# radv-mmq-repro

Reproducer for a rare wrong output element in llama.cpp's `mul_mmq` Vulkan compute shader on RADV (Radeon 680M, gfx1035).

It runs the same quantized matmul many times with identical inputs and compares every result to the CPU backend. All you need is Docker and the GPU.

## Run

```sh
RUN="docker run --rm --device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128)"

# Ubuntu 26.04's Mesa (26.2.x)
docker build -f Dockerfile.repro -t mmq-repro .
$RUN mmq-repro q4_K 2688 384 1024 3 6000

# Mesa main, on top of the previous image
docker build -f Dockerfile.mesa --build-arg BASE=mmq-repro -t mmq-repro:mesa-main .
$RUN mmq-repro:mesa-main q4_K 2688 384 1024 3 6000

# With the workaround
$RUN -e ACO_DEBUG=force-waitdeps mmq-repro q4_K 2688 384 1024 3 6000
```

## Reading the output

The last line is the result: `N/6000 iterations wrong`. Expected is 0.

For a failing iteration, look at the NMSE: the `wrong=` element count also includes ordinary CPU/GPU rounding differences. Add `-e DUMP=1` to print the elements with large errors.

The failure rate drifts over time. If you get 0 on the first try, run it again.

## Tested on

Radeon 680M `[1002:1681]`, kernel 6.12.118 (Debian 13 host):

| Mesa | Wrong iterations |
|---|---|
| 26.2.4 | 8 / 300 |
| main `3d1639e3c8` | 25 / 3000 |
| 26.2.4 + `ACO_DEBUG=force-waitdeps` | 0 / 3000 |

Short runs at different times; the counts are not a comparison between Mesa versions.

llama.cpp is pinned in `Dockerfile.repro`. `shaders/` has the `RADV_DEBUG=shaders` dumps with default settings, `ACO_DEBUG=force-waitcnt` and `ACO_DEBUG=force-waitdeps`.
