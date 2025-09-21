import setuptools

with open("README.md", "rb") as fh:
    long_description = fh.read()

setuptools.setup(
    name="a2p",
    version="1.0.0",
    author="Yulong He",
    author_email="1183851628@qq.com",
    description="A library for mapping audio into poses.",
    long_description_content_type="text/markdown",
    url="https://github.com/he-yulong/A2P",
    packages=setuptools.find_packages(),
    install_requires=[
        'scipy>=1.10.1',
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    include_package_data=True
)