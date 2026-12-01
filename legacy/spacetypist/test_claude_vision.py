#!/usr/bin/env python3
"""Diagnostic script to test Claude API with and without vision."""

import base64
import io
import os
from anthropic import Anthropic
from PIL import Image, ImageDraw

# Use the same API key from smoke.sh
API_KEY = "<REDACTED: use $ANTHROPIC_API_KEY>"
MODEL = "claude-fable-5"

client = Anthropic(api_key=API_KEY)

print("="*60)
print("Test 1: Simple text-only request")
print("="*60)
try:
    response = client.messages.create(
        model=MODEL,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say 'hello' in JSON format: {\"message\": \"hello\"}"}]
    )
    print(f"✓ Success! Got {len(response.content)} blocks")
    for i, block in enumerate(response.content):
        print(f"  Block {i}: {type(block).__name__}")
        if hasattr(block, 'text'):
            print(f"    Text: {block.text[:100]}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\n" + "="*60)
print("Test 2: Very small test image (100x100 solid red)")
print("="*60)
try:
    # Create a tiny test image
    img = Image.new('RGB', (100, 100), color='red')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    img_b64 = base64.standard_b64encode(buf.read()).decode()
    
    print(f"Image size: {len(img_b64)} characters (base64)")
    
    response = client.messages.create(
        model=MODEL,
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    }
                },
                {
                    "type": "text",
                    "text": "What color is this image? Reply in JSON: {\"color\": \"...\"}"
                }
            ]
        }]
    )
    print(f"✓ Success! Got {len(response.content)} blocks")
    for i, block in enumerate(response.content):
        print(f"  Block {i}: {type(block).__name__}")
        if hasattr(block, 'text'):
            print(f"    Text: {block.text[:100]}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\n" + "="*60)
print("Test 3: Larger image (672x672 like spacetypist)")
print("="*60)
try:
    # Create image similar to spacetypist (3x3 grid of 224px tiles)
    img = Image.new('RGB', (672, 672), color='blue')
    draw = ImageDraw.Draw(img)
    # Draw a green circle in the center
    draw.ellipse([236, 236, 436, 436], fill='green')
    
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    img_b64 = base64.standard_b64encode(buf.read()).decode()
    
    print(f"Image size: {len(img_b64)} characters (base64)")
    
    response = client.messages.create(
        model=MODEL,
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    }
                },
                {
                    "type": "text",
                    "text": "What do you see? Reply in JSON: {\"description\": \"...\"}"
                }
            ]
        }]
    )
    print(f"✓ Success! Got {len(response.content)} blocks")
    for i, block in enumerate(response.content):
        print(f"  Block {i}: {type(block).__name__}")
        if hasattr(block, 'text'):
            print(f"    Text: {block.text[:200]}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\n" + "="*60)
print("Summary")
print("="*60)
print("If test 1 passed but tests 2-3 failed, the model doesn't support vision.")
print("If all tests failed, there's an API key or model access issue.")
print("If all tests passed, the problem is specific to the actual images being sent.")
