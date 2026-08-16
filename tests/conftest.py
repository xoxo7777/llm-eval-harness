"""Shared test fixtures and configuration."""
import asyncio
import sys
import os
import pytest

# Make sure src is on the path when running tests from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest_plugins = ["pytest_asyncio"]
