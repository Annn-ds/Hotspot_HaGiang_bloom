"""
Setup script for Hyperspectral Flower Blooming Detection
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="hyperspectral-flower-blooming",
    version="1.0.0",
    author="Thiên Ân",
    author_email="thienan1010@gmail.com",
    description="Deep Learning-based flower bloom hotspot detection using satellite imagery",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Noiceboi/Hyperspectral_Flower_Blooming",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: GIS",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.7.0",
            "flake8>=6.1.0",
            "mypy>=1.5.0",
        ],
        "web": [
            "flask>=2.3.0",
            "gunicorn>=21.0.0",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "ipykernel>=6.25.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "flower-detect=run_pipeline:main",
            "flower-train=scripts.train_model1:main",
            "flower-visualize=scripts.visualize_hotspots:main",
        ],
    },
)
