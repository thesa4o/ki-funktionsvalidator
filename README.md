# KI-gestützter Funktionsvalidator

A Python tool that uses a large language model via the HuggingFace Inference API 
to automatically generate unit tests for Python functions and evaluate correctness.

## What it does
1. Parses a Python function using Python's built-in `ast` module
2. Calls an LLM to generate assert-based test cases from a natural language description
3. Executes the generated tests dynamically
4. Calls the LLM again to return a structured JSON correctness verdict

## Stack
Python | HuggingFace Inference API | ast | requests

## Setup
Set your HuggingFace token as an environment variable:HF_TOKEN=your_token_here
Then run:
python Vdemo.py

## Note
The default model may need updating as HuggingFace periodically deprecates models on their free inference API.
