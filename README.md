# Character Blend Shape Inference CLI

A command-line tool for predicting 3D character facial blend shape parameters from natural language descriptions using LLM prompt engineering.

## Overview

This tool takes a text description of a character's face and outputs 15 blend shape parameter values (0.0-1.0) that can be used in 3D game engines or character design software. It uses a pre-trained LLM (via Groq API) with prompt engineering and few-shot examples rather than traditional training.

## Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables
Create a `.env` file in the project directory with your API key:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

Get your key from:
- **GROQ_API_KEY**: https://groq.com (free tier available)

## Quick Start

### Basic Usage
```bash
python main_cleaned.py "A tall man with a wide jaw"
```

### With Reasoning
```bash
python main_cleaned.py "Elderly woman with sunken cheeks" --reason
```

### Custom Configuration
```bash
python main_cleaned.py "Villain" --temperature 0.1 --few-shot 7 --reason --verbose
```

## Command-Line Arguments

### Positional Arguments

| Argument | Description |
|----------|-------------|
| `description` | Character description (required). Can be a single word or full sentence. |

### Description Options

| Flag | Description |
|------|-------------|
| `-d`, `--description TEXT` | Alternative way to provide description (if not using positional) |

### Model Configuration

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model` | string | llama-3.1-8b-instant | LLM model to use for inference |
| `--temperature` | float | 0.2 | Sampling temperature (lower = more deterministic, 0.0-2.0) |
| `--max-tokens` | int | 512 | Maximum tokens in LLM response |
| `--top-p` | float | 1.0 | Nucleus sampling parameter (0.0-1.0) |
| `--few-shot` | int | 5 | Number of in-context examples to include (0-5) |
| `--schema-mode` | choice | standard | Parameter schema mode: `standard`, `enriched`, or `keys_only` |
| `--retry-limit` | int | 3 | Max retry attempts on inference failure |
| `--retry-delay` | float | 2.0 | Delay between retries in seconds |

### Output Options

| Flag | Description |
|------|-------------|
| `--reason` | Include reasoning explanation for why parameters received their values |
| `-v`, `--verbose` | Show detailed parameter table with all 15 values and deltas |

## Parameters

The tool predicts 15 facial blend shape parameters (all float values 0.0-1.0):

| Parameter | 0.0 Means | 1.0 Means |
|-----------|-----------|-----------|
| jaw_width | Narrow jaw | Wide jaw |
| face_width | Narrow face | Wide face |
| cheekbone_prominence | Flat cheeks | High cheekbones |
| chin_length | Short chin | Long chin |
| forehead_height | Low forehead | High forehead |
| eye_size | Small eyes | Large eyes |
| eye_spacing | Close-set eyes | Wide-set eyes |
| nose_width | Narrow nose | Wide nose |
| nose_length | Short nose | Long nose |
| lip_fullness | Thin lips | Full lips |
| age_appearance | Young/child | Elderly |
| face_weight | Gaunt/thin | Heavy/full |
| brow_thickness | Thin brows | Thick brows |
| face_roundness | Angular/sharp | Round/soft |
| ear_size | Small ears | Large ears |

## Examples

### Example 1: Basic Description
```bash
python main_cleaned.py "A tall man with a wide jaw and thick eyebrows"
```

**Output:**
```
======================================================================
Character Description Inference
======================================================================
Description: A tall man with a wide jaw and thick eyebrows
Config:
  Model:        llama-3.1-8b-instant
  Temperature:  0.2
  Max tokens:   512
  Few-shot:     5
  Schema mode:  standard
Reasoning:   No
======================================================================

Predicted Parameters (sorted by activation strength):
----------------------------------------------------------------------
  brow_thickness            0.75  ▶ ████████████████      HIGH (Δ+0.25)
  jaw_width                 0.82  ▶ ████████████████      HIGH (Δ+0.32)
  face_width                0.68  ▶ █████████████         HIGH (Δ+0.18)
  chin_length               0.59  ▶ ██████████            HIGH (Δ+0.09)
  forehead_height           0.55  ▶ ██████                HIGH (Δ+0.05)
  ...
```

### Example 2: With Reasoning
```bash
python main_cleaned.py "Mysterious sorceress" --reason
```

**Output includes:**
```
======================================================================
Reasoning:
======================================================================
The description suggests an ethereal, otherworldly appearance. High 
cheekbones and a narrow face create an elegant, mystical look. 
Larger eyes convey wisdom and intensity, while pale features suggest 
a supernatural quality.
```

### Example 3: Custom Temperature & Few-Shot
```bash
python main_cleaned.py "Villain" --temperature 0.1 --few-shot 3
```

Lower temperature (0.1) = more consistent predictions
Fewer examples (3) = faster response, less context

### Example 4: Enriched Schema with Verbose
```bash
python main_cleaned.py "Child" --schema-mode enriched --verbose
```

Enriched schema provides more semantic detail to the LLM.
Verbose shows detailed parameter table.

### Example 5: Custom Model
```bash
python main_cleaned.py "description" --model llama-3.3-70b --temperature 0.05
```

Note: At this point 2 model that are proven work is `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`

## Default Configuration

Located in `INFERENCE_CONFIG`:
```python
INFERENCE_CONFIG = {
    "model":         "llama-3.1-8b-instant",
    "temperature":   0.2,
    "max_tokens":    512,
    "top_p":         1.0,
    "retry_limit":   3,
    "retry_delay":   2,
    "n_few_shot":    5,
    "schema_mode": "standard"
}
```

## Output Interpretation

### Delta Visualization
The output shows each parameter's **delta from neutral (0.5)**:
- `▶` (arrow right) = above neutral (parameter activated)
- `◀` (arrow left) = below neutral (parameter deactivated)
- Status: `HIGH` / `LOW` / `NEUTRAL`

### Verbose Mode Example
With `--verbose`, see detailed table:
```
Parameter                        Value    Neutral      Delta
----------------------------------------------------------------------
jaw_width                      0.823      0.500    +0.323
face_width                     0.680      0.500    +0.180
age_appearance                 0.420      0.500    -0.080
```


