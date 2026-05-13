# -*- coding: utf-8 -*-

import json
import pandas as pd
import numpy as np
import warnings
import os
import time
import argparse
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

warnings.filterwarnings('ignore')

features = [
    'jaw_width','face_width','cheekbone_prominence','chin_length','forehead_height',
    'eye_size','eye_spacing','nose_width','nose_length','lip_fullness',
    'age_appearance','face_weight','brow_thickness','face_roundness','ear_size'
]

GROQ_API_KEY = os.getenv('GROQ_API_KEY')
NGROK_TOKEN = os.getenv('NGROK_TOKEN')
client = Groq(api_key=GROQ_API_KEY)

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

PARAMETER_SCHEMA = {
    "jaw_width":            "Width of the jaw. 0.0 = very narrow jaw, 1.0 = very wide jaw.",
    "face_width":           "Overall width of the face. 0.0 = very narrow face, 1.0 = very wide face.",
    "cheekbone_prominence": "How prominent the cheekbones are. 0.0 = flat, 1.0 = very high cheekbones.",
    "chin_length":          "Length of the chin. 0.0 = very short chin, 1.0 = very long chin.",
    "forehead_height":      "Height of the forehead. 0.0 = low forehead, 1.0 = very high forehead.",
    "eye_size":             "Size of the eyes. 0.0 = very small eyes, 1.0 = very large eyes.",
    "eye_spacing":          "Distance between the eyes. 0.0 = very close-set, 1.0 = very wide-set.",
    "nose_width":           "Width of the nose. 0.0 = very narrow nose, 1.0 = very wide/flat nose.",
    "nose_length":          "Length of the nose. 0.0 = very short nose, 1.0 = very long nose.",
    "lip_fullness":         "Fullness of the lips. 0.0 = very thin lips, 1.0 = very full lips.",
    "age_appearance":       "Apparent age. 0.0 = child/very young, 1.0 = very elderly.",
    "face_weight":          "Facial fullness/fat. 0.0 = gaunt/very thin, 1.0 = very heavy/full face.",
    "brow_thickness":       "Thickness of the eyebrows. 0.0 = very thin brows, 1.0 = very thick/heavy brows.",
    "face_roundness":       "Overall face shape. 0.0 = very angular/sharp, 1.0 = very round/soft.",
    "ear_size":             "Size of the ears. 0.0 = very small ears, 1.0 = very large ears.",
}

PARAMETER_SCHEMA_ENRICHED = {
    "jaw_width":            "Width of the jaw bone. 0.0 = very narrow pointed jaw (elf-like), 0.5 = average human jaw, 1.0 = very wide square jaw (wrestler-like). Influenced by words: square, wide, broad, narrow, pointed, delicate.",
    "face_width":           "Overall horizontal width of the face at its widest point. 0.0 = very narrow elongated face, 0.5 = oval average, 1.0 = very wide round face. Influenced by: round, broad, wide, narrow, elongated, gaunt.",
    "cheekbone_prominence": "How much the cheekbones protrude. 0.0 = flat sunken cheeks, 0.5 = average, 1.0 = very high sharp cheekbones. Influenced by: high cheekbones, hollow cheeks, sunken, prominent, sharp.",
    "chin_length":          "Vertical length of the chin below the lip. 0.0 = very short receding chin, 0.5 = average, 1.0 = very long prominent chin. Influenced by: pointed chin, long chin, weak chin, receding.",
    "forehead_height":      "Vertical height of the forehead. 0.0 = very low forehead, 0.5 = average, 1.0 = very high broad forehead. Influenced by: high forehead, broad forehead, low brow, receding hairline.",
    "eye_size":             "Physical size of the eyes. 0.0 = very small beady eyes, 0.5 = average, 1.0 = very large wide eyes. Influenced by: big eyes, small eyes, wide eyes, beady, narrow, almond.",
    "eye_spacing":          "Horizontal distance between the eyes. 0.0 = very close-set eyes, 0.5 = average, 1.0 = very wide-set eyes. Influenced by: wide-set, close-set, far apart, narrow.",
    "nose_width":           "Width of the nose bridge and nostrils. 0.0 = very narrow thin nose, 0.5 = average, 1.0 = very wide flat broad nose. Influenced by: broad nose, flat nose, narrow nose, button nose.",
    "nose_length":          "Vertical length of the nose. 0.0 = very short upturned nose, 0.5 = average, 1.0 = very long nose. Influenced by: long nose, short nose, upturned, hooked, aquiline.",
    "lip_fullness":         "Volume and fullness of both lips. 0.0 = very thin tight lips, 0.5 = average, 1.0 = very full plump lips. Influenced by: full lips, thin lips, plump, tight-lipped.",
    "age_appearance":       "How old the character appears visually. 0.0 = infant/very young child, 0.5 = young adult (25-30), 1.0 = very elderly (80+). Influenced by: young, old, elderly, aged, wrinkled, youthful, child, teen.",
    "face_weight":          "Amount of fat/fullness in the face. 0.0 = extremely gaunt hollow face, 0.5 = average, 1.0 = very heavy chubby full face. Influenced by: chubby, gaunt, hollow, plump, fat, thin, skeletal.",
    "brow_thickness":       "Thickness of the eyebrows. 0.0 = very thin barely-visible brows, 0.5 = average, 1.0 = very thick bushy heavy brows. Influenced by: thick brows, thin brows, bushy, heavy brow, pencil-thin.",
    "face_roundness":       "Overall face shape from angular to round. 0.0 = very sharp angular face, 0.5 = average oval, 1.0 = very round soft face. Influenced by: round, soft, angular, sharp, hard, gentle.",
    "ear_size":             "Physical size of the ears. 0.0 = very small close ears, 0.5 = average, 1.0 = very large prominent ears. Influenced by: large ears, small ears, prominent, elfin.",
}

FEW_SHOT_EXAMPLES = [
    {
        "description": "A heavyset man with a wide jaw, thick brows, and a broad face",
        "output": {
            "jaw_width": 0.87, "face_width": 0.73, "cheekbone_prominence": 0.62,
            "chin_length": 0.41, "forehead_height": 0.53, "eye_size": 0.47,
            "eye_spacing": 0.65, "nose_width": 0.64, "nose_length": 0.54,
            "lip_fullness": 0.38, "age_appearance": 0.51, "face_weight": 0.85,
            "brow_thickness": 0.73, "face_roundness": 0.66, "ear_size": 0.62
        }
    },
    {
        "description": "An elderly woman with sunken cheeks, a narrow jaw, and deep-set small eyes",
        "output": {
            "jaw_width": 0.25, "face_width": 0.35, "cheekbone_prominence": 0.30,
            "chin_length": 0.40, "forehead_height": 0.60, "eye_size": 0.25,
            "eye_spacing": 0.45, "nose_width": 0.35, "nose_length": 0.60,
            "lip_fullness": 0.20, "age_appearance": 0.95, "face_weight": 0.20,
            "brow_thickness": 0.30, "face_roundness": 0.20, "ear_size": 0.55
        }
    },
    {
        "description": "A teenage girl with a soft round face, big wide eyes, and a small upturned nose",
        "output": {
            "jaw_width": 0.30, "face_width": 0.55, "cheekbone_prominence": 0.45,
            "chin_length": 0.25, "forehead_height": 0.50, "eye_size": 0.85,
            "eye_spacing": 0.60, "nose_width": 0.25, "nose_length": 0.20,
            "lip_fullness": 0.55, "age_appearance": 0.15, "face_weight": 0.55,
            "brow_thickness": 0.25, "face_roundness": 0.80, "ear_size": 0.40
        }
    },
    {
        "description": "A menacing villain with an air of cruelty and cold intelligence",
        "output": {
            "jaw_width": 0.70, "face_width": 0.55, "cheekbone_prominence": 0.75,
            "chin_length": 0.55, "forehead_height": 0.65, "eye_size": 0.35,
            "eye_spacing": 0.40, "nose_width": 0.45, "nose_length": 0.55,
            "lip_fullness": 0.25, "age_appearance": 0.55, "face_weight": 0.40,
            "brow_thickness": 0.70, "face_roundness": 0.20, "ear_size": 0.50
        }
    },
    {
        "description": "Warrior",
        "output": {
            "jaw_width": 0.75, "face_width": 0.65, "cheekbone_prominence": 0.65,
            "chin_length": 0.50, "forehead_height": 0.55, "eye_size": 0.50,
            "eye_spacing": 0.50, "nose_width": 0.55, "nose_length": 0.50,
            "lip_fullness": 0.40, "age_appearance": 0.40, "face_weight": 0.55,
            "brow_thickness": 0.70, "face_roundness": 0.35, "ear_size": 0.50
        }
    },
]

CONTROL_MODEL = "llama-3.1-8b-instant"

def preprocess_description(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Description must be a string.")
    text = text.strip()
    if len(text) == 0:
        raise ValueError("Description is empty.")
    if len(text) > 500:
        text = text[:500]
    return text

def build_schema_block(mode="standard") -> str:
    if mode == "keys_only":
      lines = ["Output ONLY a JSON object with these 15 keys (float values 0.0 to 1.0):"]
      for param in features:
          lines.append(f"  {param}")
      return "\n".join(lines)

    schema = PARAMETER_SCHEMA_ENRICHED if mode == "enriched" else PARAMETER_SCHEMA
    lines = ["Output ONLY a JSON object with these 15 keys (float values 0.0 to 1.0):"]
    for param, desc in schema.items():
        lines.append(f"  {param}: {desc}")
    return "\n".join(lines)

def build_few_shot_block(n: int) -> str:
    lines = ["Examples:"]
    for ex in FEW_SHOT_EXAMPLES[:n]:
        lines.append(f'\nDescription: "{ex["description"]}"')
        lines.append(f'Output: {json.dumps(ex["output"])}')
    return "\n".join(lines)

def build_prompt(description: str, config=INFERENCE_CONFIG, reason=False) -> tuple[str, str]:
    cleaned = preprocess_description(description)
    system_message = (
        "You are a character design assistant for a 3D game engine. "
        "Given a natural language description of a character's face, "
        "you output a JSON object mapping facial blend shape parameters to float values.\n\n"
        + build_schema_block(config['schema_mode'])
        + "\n\nDo not include any explanation, markdown, or extra text. "
        "Output only the raw JSON object.\n\n"
        + build_few_shot_block(config['n_few_shot'])
    )

    if reason:
      system_message = (
        "You are a character design assistant for a 3D game engine. "
        "Given a natural language description of a character's face, "
        "you output a JSON object with exactly two fields:\n\n"
        "1. 'parameters': an object containing 15 blend shape float values (0.0 to 1.0)\n"
        "2. 'reasoning': a plain English explanation (2-4 sentences) of why the most "
        "significantly activated parameters received their values, "
        "referencing specific words or phrases from the description. "
        "Write the reasoning so a non-technical person can understand it.\n\n"
        + build_schema_block(config['schema_mode'])
        + "\n\nOutput format:\n"
        '{"parameters": {...}, "reasoning": "..."}\n\n'
        "Do not include any explanation, markdown, or extra text outside the JSON object.\n\n"
        + build_few_shot_block(config['n_few_shot'])
      )

    user_message = f'Description: "{cleaned}"\nOutput:'
    return system_message, user_message

def parse_response(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None

    if "parameters" not in parsed or "reasoning" not in parsed:
      if not all(k in parsed for k in features):
          return None

      clamped = {}
      for k in features:
          try:
              clamped[k] = float(np.clip(float(parsed[k]), 0.0, 1.0))
          except (TypeError, ValueError):
              return None

      return clamped

    params = parsed["parameters"]
    if not all(k in params for k in features):
        return None

    clamped = {}
    for k in features:
        try:
            clamped[k] = float(np.clip(float(params[k]), 0.0, 1.0))
        except (TypeError, ValueError):
            return None

    return {
        "parameters": clamped,
        "reasoning":  str(parsed["reasoning"]).strip()
    }

def run_inference(description: str, config: dict, reason=False) -> dict | None:
    system_msg, user_msg = build_prompt(description, config, reason)

    for attempt in range(config['retry_limit']):
        try:
            response = client.chat.completions.create(
                model=config['model'],
                temperature=config['temperature'],
                max_tokens=(config['max_tokens']),
                top_p=config['top_p'],
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ]
            )
            raw_text = response.choices[0].message.content
            parsed = parse_response(raw_text)
            if parsed is not None:
                return parsed
            else:
                time.sleep(config['retry_delay'])
        except Exception as e:
            raise e

    return None


def main():
    """CLI entry point for running inference on character descriptions."""
    parser = argparse.ArgumentParser(
        description="Character blend shape inference CLI using LLM prompt engineering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_cleaned.py "A tall man with a wide jaw"
  python main_cleaned.py "Elderly woman" --temperature 0.3 --few-shot 3
  python main_cleaned.py "Villain" --model llama-3.3-70b --temperature 0.1 --reason
  python main_cleaned.py "description" --temperature 0.2 --schema-mode enriched --verbose --reason
        """
    )

    parser.add_argument(
        'description',
        nargs='?',
        help='Character description (or use --description flag)'
    )
    parser.add_argument(
        '-d', '--description',
        dest='desc_flag',
        help='Character description (alternative to positional argument)'
    )
    
    # Individual config parameters
    parser.add_argument(
        '--model',
        default=None,
        help=f'LLM model name [default: {INFERENCE_CONFIG["model"]}]'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=None,
        help=f'Temperature for sampling [default: {INFERENCE_CONFIG["temperature"]}]'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=None,
        help=f'Max tokens in response [default: {INFERENCE_CONFIG["max_tokens"]}]'
    )
    parser.add_argument(
        '--top-p',
        type=float,
        default=None,
        help=f'Top-p (nucleus sampling) [default: {INFERENCE_CONFIG["top_p"]}]'
    )
    parser.add_argument(
        '--few-shot',
        type=int,
        default=None,
        help=f'Number of few-shot examples [default: {INFERENCE_CONFIG["n_few_shot"]}]'
    )
    parser.add_argument(
        '--schema-mode',
        choices=['standard', 'enriched', 'keys_only'],
        default=None,
        help=f'Parameter schema mode [default: {INFERENCE_CONFIG["schema_mode"]}]'
    )
    parser.add_argument(
        '--retry-limit',
        type=int,
        default=None,
        help=f'Max retry attempts [default: {INFERENCE_CONFIG["retry_limit"]}]'
    )
    parser.add_argument(
        '--retry-delay',
        type=float,
        default=None,
        help=f'Delay between retries in seconds [default: {INFERENCE_CONFIG["retry_delay"]}]'
    )
    parser.add_argument(
        '--reason',
        action='store_true',
        help='Include reasoning explanation for predictions'
    )
    
    # Output options
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Verbose output with full details'
    )

    args = parser.parse_args()

    # Get description from positional or flag argument
    description = args.description or args.desc_flag
    if not description:
        parser.print_help()
        print("\nError: Description required. Provide as positional argument or --description flag.")
        return 1

    # Build config: start with INFERENCE_CONFIG defaults
    config = INFERENCE_CONFIG.copy()

    # Override with individual arguments if provided
    if args.model is not None:
        config['model'] = args.model
    if args.temperature is not None:
        config['temperature'] = args.temperature
    if args.max_tokens is not None:
        config['max_tokens'] = args.max_tokens
    if args.top_p is not None:
        config['top_p'] = args.top_p
    if args.few_shot is not None:
        config['n_few_shot'] = args.few_shot
    if args.schema_mode is not None:
        config['schema_mode'] = args.schema_mode
    if args.retry_limit is not None:
        config['retry_limit'] = args.retry_limit
    if args.retry_delay is not None:
        config['retry_delay'] = args.retry_delay

    print(f"\n{'='*70}")
    print(f"Character Description Inference")
    print(f"{'='*70}")
    print(f"Description: {description}")
    print(f"Config:")
    print(f"  Model:        {config['model']}")
    print(f"  Temperature:  {config['temperature']}")
    print(f"  Max tokens:   {config['max_tokens']}")
    print(f"  Few-shot:     {config['n_few_shot']}")
    print(f"  Schema mode:  {config['schema_mode']}")
    print(f"Reasoning:   {'Yes' if args.reason else 'No'}")
    print(f"{'='*70}\n")

    # Run inference
    result = run_inference(description, config, reason=args.reason)

    if result is None:
        print("Error: Inference failed. Please check the description and try again.")
        return 1

    # Parse result based on whether reasoning was requested
    if args.reason and isinstance(result, dict) and "reasoning" in result:
        parameters = result["parameters"]
        reasoning = result["reasoning"]
    else:
        parameters = result if isinstance(result, dict) else {}
        reasoning = None

    # Display parameters
    print("Predicted Parameters (sorted by activation strength):")
    print("-" * 70)
    sorted_params = sorted(parameters.items(), key=lambda x: abs(x[1] - 0.5), reverse=True)

    for feat, val in sorted_params:
        delta = val - 0.5
        bar_width = int(abs(delta) * 20)
        bar = ('█' * bar_width).ljust(10)
        direction = '▶' if delta > 0 else '◀'
        status = "HIGH" if delta > 0 else "LOW " if delta < 0 else "NEUTRAL"
        print(f"  {feat:<25} {val:>6.2f}  {direction} {bar}  {status} (Δ{delta:+.2f})")

    # Display reasoning if available
    if reasoning:
        print(f"\n{'='*70}")
        print("Reasoning:")
        print(f"{'='*70}")
        print(f"{reasoning}\n")

    # Verbose mode: show all parameters in table format
    if args.verbose:
        print(f"\n{'='*70}")
        print("Detailed Parameters Table:")
        print(f"{'='*70}")
        print(f"{'Parameter':<30} {'Value':>8} {'Neutral':>8} {'Delta':>8}")
        print("-" * 70)
        for feat in features:
            val = parameters.get(feat, 0.0)
            delta = val - 0.5
            print(f"{feat:<30} {val:>8.3f} {0.5:>8.3f} {delta:>+8.3f}")

    print(f"\n{'='*70}\n")
    return 0


if __name__ == '__main__':
    exit(main())