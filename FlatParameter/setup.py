from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='py_flatparameter',
    ext_modules=[
        CppExtension(
            name='py_flatparameter',
            sources=['py_flatparameter.cpp'],  # your cpp file
            extra_compile_args=['-O3'],
        ),
    ],
    cmdclass={'build_ext': BuildExtension}
)
