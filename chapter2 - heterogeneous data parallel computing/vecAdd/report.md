##### How many flops are done by this kernel?

1 FLOP, per output element (a[i] + b[i]) so a total of n FLOPS

##### how many bytes are moved to and from DRAM?

all vectors are of length n, so in total we read 2n (a,b) and write n(c) for a total of 3n read/writes. 3n*4(fp32) = 12n bytes


###### what is the arithmetic intensity? 

arithimetic intensity is simply FLOPS/BYTES, SO HERE WE HAVE n/12n == 0.0833 FLOP/byte, e.g for every byte of data moved, we do ~0.0833 operations.

##### Compare that with your 1080's ridge point (~30 FLOP/byte). Is the kernel memory-bound or compute-bound?

massively memory bound. memory bound is anything < than the ridge point. the ridge pooint is essentially saying, for every byte moved we need to do 30 operations to sature our compute resource, if we do any less than 30 operations per byte, we are unable to sature the compute resource, and thus are memory bound.

##### At ~320 GB/s, what's the best possible kernel time for n = 100'000'000?

we have 100'000'000*12*1e-9 gb of data, so best kernel time is 1.2gb/320gb/s = 3.75ms, since we are memory bound this is the only number that dictates total kernal time; howlong does it take to get the data to the compute resource. 

the actual kernel only achieved about 150gb/s bandwidth, 100'000'000*12*1e-9 / 8ms
```
==45816== Profiling application: ./vecadd explicit 100000000
==45816== Warning: 36 API trace records have same start and end timestamps.
This can happen because of short execution duration of CUDA APIs and low timer resolution on the underlying operating system.
==45816== Profiling result:
            Type  Time(%)      Time     Calls       Avg       Min       Max  Name
 GPU activities:   66.23%  119.05ms         2  59.525ms  58.503ms  60.546ms  [CUDA memcpy HtoD]
                   29.31%  52.691ms         1  52.691ms  52.691ms  52.691ms  [CUDA memcpy DtoH]
                    4.45%  8.0010ms         1  8.0010ms  8.0010ms  8.0010ms  vecAddKernel(float*, float*, float*, int)
      API calls:   53.92%  207.24ms         3  69.080ms  58.712ms  87.584ms  cudaMemcpy
                   43.00%  165.25ms         3  55.084ms  3.8333ms  157.06ms  cudaMalloc
                    2.81%  10.811ms         3  3.6037ms  2.7203ms  4.3941ms  cudaFree
                    0.26%  1.0147ms         1  1.0147ms  1.0147ms  1.0147ms  cudaLaunchKernel
                    0.00%  14.085us       114     123ns       0ns     975ns  cuDeviceGetAttribute
                    0.00%  6.1790us         1  6.1790us  6.1790us  6.1790us  cudaDeviceSynchronize
                    0.00%  2.8180us         1  2.8180us  2.8180us  2.8180us  cuDeviceGetPCIBusId
                    0.00%     976ns         2     488ns     217ns     759ns  cuDeviceGet
                    0.00%     868ns         1     868ns     868ns     868ns  cuDeviceGetName
                    0.00%     650ns         1     650ns     650ns     650ns  cudaGetLastError
                    0.00%     542ns         3     180ns       0ns     542ns  cuDeviceGetCount
                    0.00%     325ns         1     325ns     325ns     325ns  cuDeviceTotalMem
                    0.00%     216ns         1     216ns     216ns     216ns  cuModuleGetLoadingMode
                    0.00%     108ns         1     108ns     108ns     108ns  cuDeviceGetUuid
```


##### At ~9 TFLOP/s, how long do n = 1e8 FLOPs take? Compare that with your memory time. That gap is what "massively memory-bound" means in numbers.

1e8 / 9e12 = 1.1e-2ms 

managed vecadd is ~10x slower where managed is using `cudaMallocManaged` it seems like this isnt allocating on device at all and falling back to cpu memory
e.g its having to re-move the data over during the kernal run time. Claude seems to think this is due to concurrentManagedAccess being set to 0 by default in WSL. 
```
SUCCESS: all 1000000 results correct
'explicit' best run time: 0.074752
SUCCESS: all 1000000 results correct
'managed' best run time: 0.728064
```

infact, if i run this under nvprof i get:
```
==3378== NVPROF is profiling process 3378, command: ./vecadd bench 1000000
==3378== Warning: Unified Memory Profiling is not supported on the current configuration because a pair of devices without peer-to-peer support is detected on this multi-GPU setup. When peer mappings are not available, system falls back to using zero-copy memory. It can cause kernels, which access unified memory, to run slower. More details can be found at: http://docs.nvidia.com/cuda/cuda-c
```
interesting it refers to a pair of devices, and peer-to-peer, but i only have a single device! either way we can clearly say it saying we are falling back to zero-copy memory, which means the gpu is reading host memory directly over PCIe every time rather, rather than the faster DRAM access, in our case our bandwidth here would be maxed out at ~12GB/s (PCIe) rather than ~320gB(DRAM)


Also interestingly, even on the self-managed version, where we manually move the data outside of the kernel e.g 'cudaMalloc(&a_d, bytes)' we arnt getting great use of our bandwidth:


for n = 1e8 = 3 * 4e-2gB in 4.9ms -> 1.2gb / (4.9e-3) s = 242 GB/s which is ~76% of the theoretical bandwidth 320Gb/s 
for n = 1e7 = 3 * 4e-2gB in 0.7ms -> 1.2e-1gb / (7e-4) s = ~171 GB/s which is ~53% of the theoretical bandwidth 320Gb/s 
for n = 1e6 = 3 * 4e-3gB in 0.07ms
for n = 1e5 = 3 * 4e-4gB  in 0.01ms
for n = 1e4 = 3 * 4e-5gB  in 0.004096ms
for n = 1e3 = 3 * 4e-6gB  in 0.004096ms (launch overhead bound somewhere between 1e3 and 1e5)