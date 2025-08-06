from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='fused_linear_relu',
    ext_modules=[
        CUDAExtension(
            name='fused_linear_relu',
            sources=['fused_linear_relu.cu'],
            extra_compile_args={
                'cxx': [],
                'nvcc': [
                    '-O3',
                    '-use_fast_math',
                    '-gencode=arch=compute_70,code=sm_70',
                    '-gencode=arch=compute_86,code=sm_86',
                ]
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
