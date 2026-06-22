from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="snowvision",
    version="0.1.0",
    description="Robust Image Enhancement Pipeline for Snowy Conditions",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/SnowVision",
    license="MIT",
    packages=find_packages(exclude=["tests", "scripts", "config", "examples"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "opencv-python>=4.5.0",
        "Pillow>=9.0.0",
        "PyYAML>=6.0",
    ],
    extras_require={
        "dl": ["torch>=1.10.0", "torchvision>=0.11.0"],
        "metrics": ["piq>=0.7.0"],
        "viz": ["matplotlib>=3.5.0"],
        "dev": ["pytest>=7.0.0"],
        "all": [
            "torch>=1.10.0", "torchvision>=0.11.0",
            "piq>=0.7.0", "matplotlib>=3.5.0",
            "pytest>=7.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="image enhancement, snow, adverse weather, computer vision, deep learning",
)
