"""Diverse prompt and question formulation templates for all OCR & VQA task types."""
from __future__ import annotations

import random

# ---- Full / Grounded / Filtered / Region OCR ----

FULL_OCR_PROMPTS = [
    "Extract all visible text in this image.",
    "Transcribe every readable piece of text shown in the image in natural reading order.",
    "Read the image carefully and output all legible text.",
    "Perform complete OCR on this image without omitting any visible words or numbers.",
    "Capture all text present in the scene/document in reading order.",
    "List all readable text appearing in this image.",
]

GROUNDED_OCR_PROMPTS = [
    "Extract all visible text in this image with pixel-tight localization and structured attributes.",
    "Perform grounded OCR: transcribe every readable line and return tight spatial coordinates plus metadata.",
    "Detect, localize, and transcribe all text elements in this image with accurate coordinates.",
    "Read the full image and return structured, localized text annotations for every readable region.",
    "Locate and transcribe all visible text with precise geometry in reading order.",
]

NEG_NO_TEXT_PROMPTS = [
    "Extract all visible text in this image. If there is no text, return empty output (`no_text: true` for JSON).",
    "Transcribe any readable text in this image; if the image contains no text at all, return an empty result.",
    "Read all text in the image. Do not hallucinate text if none is visible—return empty output instead.",
    "Check this image for visible text and transcribe it. Return empty output if no text exists.",
]

REGION_OCR_PROMPTS = [
    "Extract ONLY the text whose center lies inside the bounding box {box} (normalized [x0, y0, x1, y1] in [0, 1000]). Ignore text outside this box.",
    "Read only the text located within region {box} ([x0, y0, x1, y1] on a 0–1000 grid). Exclude everything outside that rectangle.",
    "Transcribe strictly the text centered inside the crop box {box} (0..1000 normalized coordinates).",
    "Focus exclusively on the area {box} ([x0, y0, x1, y1] in [0, 1000]) and transcribe the text inside it.",
]

FILTERED_OCR_PROMPTS = [
    "Extract ONLY {pred} from this image.",
    "Transcribe strictly {pred}, ignoring all other text in the image.",
    "Filter the visible text and return only {pred}.",
    "Read and output exclusively {pred} from this image.",
]

SPOT_TEXT_PROMPTS = [
    'Locate the exact position of the text "{q}" in this image. If it does not appear, return `{{"matches": []}}`.',
    'Find where "{q}" appears in this image and return its coordinates. Return `{{"matches": []}}` if absent.',
    'Spot the text "{q}" and output its bounding geometry. If not present anywhere, return `{{"matches": []}}`.',
    'Search the image for "{q}" and localize it precisely; if missing, output `{{"matches": []}}`.',
]

# ---- Classic VQA ----

VQA_PRESENCE_PROMPTS = [
    'Does the text "{q}" appear in this image? Answer ONLY "yes" or "no".',
    'Is "{q}" visible anywhere in this image? Reply with "yes" or "no" only.',
    'Check whether the phrase "{q}" is present in the image. Output only "yes" or "no".',
    'Can you find "{q}" written in this image? Answer strictly "yes" or "no".',
    'Verify if "{q}" appears on the image (answer "yes" or "no").',
]

VQA_COUNT_PROMPTS = [
    "How many {noun} are visible in this image? Answer with a single integer only.",
    "Count the total number of {noun} in this image. Return only the integer.",
    "Give the exact count of {noun} shown in the image as a single number.",
    "What is the number of {noun} appearing in this image? Respond with an integer only.",
]

VQA_READING_ORDER_FIRST_PROMPTS = [
    "What is the first readable text line in natural reading order in this image? Return ONLY that exact line.",
    "Transcribe the very first line of text you would read in this image. Output only that line.",
    "Which text line comes first in reading order? Return ONLY the exact text of that line.",
    "Read the opening (first) text line of this image and return it verbatim.",
]

VQA_READING_ORDER_LAST_PROMPTS = [
    "What is the last readable text line in natural reading order in this image? Return ONLY that exact line.",
    "Transcribe the final line of text in reading order in this image. Output only that line.",
    "Which text line appears last in reading order? Return ONLY its exact text.",
    "Read the closing (last) text line of this image and return it verbatim.",
]

VQA_SPATIAL_BELOW_PROMPTS = [
    'What text line appears directly below "{anchor}" in this image? Return ONLY that text line.',
    'Look immediately underneath "{anchor}". What line of text is written there? Output ONLY that line.',
    'Find "{anchor}" and transcribe the line situated directly below it. Return ONLY that line.',
    'Which line sits right under "{anchor}"? Return ONLY the exact text.',
]

VQA_SPATIAL_ABOVE_PROMPTS = [
    'What text line appears directly above "{anchor}" in this image? Return ONLY that text line.',
    'Look immediately above "{anchor}". What line of text is written there? Output ONLY that line.',
    'Find "{anchor}" and transcribe the line situated directly above it. Return ONLY that line.',
]

VQA_COLOR_PROMPTS = [
    'What is the primary color of the text "{txt}"? Answer with a hex code (e.g. #FF0000) or basic color name.',
    'Identify the main ink/foreground color used for "{txt}" (hex code like #1A2B3C or basic color name).',
    'What color is the text "{txt}" rendered in? Reply with a hex color or simple color name.',
]

VQA_SCRIPT_PROMPTS = [
    'What ISO-15924 script code (e.g. Latn, Cyrl, Arab, Hans, Hant, Jpan, Deva) is used for "{txt}"? Answer with the 4-letter code only.',
    'Identify the 4-letter ISO-15924 writing script of "{txt}" (e.g., Latn, Cyrl, Arab, Hans, Hant, Deva). Code only.',
    'Return ONLY the ISO-15924 script code for the text "{txt}".',
]

VQA_LANGUAGE_PROMPTS = [
    'What BCP-47 language code (e.g. en, de, ja, zh-Hant, ar) is "{txt}" written in? Answer with the code only.',
    'Identify the language of "{txt}" using its BCP-47 code (e.g. en, fr, ru, zh-Hans). Output the code only.',
    'Return ONLY the BCP-47 language tag for "{txt}".',
]

# ---- New Phase-2 Tasks ----

VQA_GROUNDED_PROMPTS = [
    '{question}\nReturn ONLY valid JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` where `evidence_box` is the tight [0, 1000] bounding box of the text supporting your answer.',
    '{question}\nProvide both the answer and its visual provenance as JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (normalized 0–1000 coordinates).',
    '{question}\nRespond strictly with JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`, locating the exact text evidence in [0, 1000] coordinates.',
]

VQA_UNANSWERABLE_PROMPTS = [
    'Question: {question}\nIf the requested information is NOT present in the image, respond with ONLY "UNANSWERABLE". Do not guess or fabricate.',
    '{question}\nAnswer concisely if visible in the image; otherwise reply strictly "UNANSWERABLE".',
    'Based solely on the text visible in this image: {question}\nIf this cannot be determined from the image, output ONLY "UNANSWERABLE".',
    '{question}\nOnly answer if explicitly supported by the image text. If missing, output "UNANSWERABLE".',
]

VQA_UNANSWERABLE_JSON_PROMPTS = [
    '{question}\nReturn ONLY valid JSON: `{{"answerable": bool, "answer": string | null}}`. Set `answerable` to `false` and `answer` to `null` if the image does not contain this information.',
    'Answer strictly from the image: {question}\nOutput JSON `{{"answerable": bool, "answer": string | null}}` (use `answerable: false, answer: null` when absent).',
]

NUMERIC_SUM_PROMPTS = [
    "Add up all {label} values visible in this image ({items_hint}). Return ONLY the final numeric total.",
    "What is the sum of the {label} shown in this image ({items_hint})? Output ONLY the number.",
    "Calculate the combined total of the {label} ({items_hint}) visible in the image. Numeric answer only.",
]

NUMERIC_DIFF_PROMPTS = [
    "What is the difference between the largest and smallest {label} shown in this image? Return ONLY the non-negative number.",
    "Subtract the lowest {label} from the highest {label} visible in this image. Output ONLY the number.",
    "Find the numerical range (max minus min) of the {label} in this image. Return ONLY the number.",
]

NUMERIC_MAX_PROMPTS = [
    "What is the largest {label} value shown in this image? Return ONLY the number.",
    "Identify the maximum {label} visible in the image. Numeric value only.",
    "Among all {label} in this image, what is the highest value? Return ONLY the number.",
]

NUMERIC_MIN_PROMPTS = [
    "What is the smallest {label} value shown in this image? Return ONLY the number.",
    "Identify the minimum {label} visible in the image. Numeric value only.",
    "Among all {label} in this image, what is the lowest value? Return ONLY the number.",
]

NUMERIC_COUNT_ABOVE_PROMPTS = [
    "How many {label} values in this image are strictly greater than {thresh}? Return ONLY an integer.",
    "Count how many {label} shown in the image exceed {thresh}. Output a single integer.",
]

RULE_TIME_PROMPTS = [
    'According to the hours/schedule shown in this image, does it apply at {query_time}? Answer ONLY "yes" or "no".',
    'Based on the posted times in this image, is {query_time} within the stated hours? Reply ONLY "yes" or "no".',
    'Check the schedule/time range in this image: would {query_time} fall inside the stated hours? Answer "yes" or "no".',
]

RULE_LIMIT_PROMPTS = [
    'According to the limit posted in this image, is {query_val} {unit} within the allowed limit? Answer ONLY "yes" or "no".',
    'Based on the sign/document, would {query_val} {unit} comply with the stated limit? Reply ONLY "yes" or "no".',
    'Does {query_val} {unit} obey the posted limit in this image? Output strictly "yes" or "no".',
]

RULE_PROHIBITION_PROMPTS = [
    'Does the sign/notice in this image explicitly prohibit {action}? Answer ONLY "yes" or "no".',
    'According to the posted text in this image, is {action} explicitly forbidden here? Reply ONLY "yes" or "no".',
    'Does this image state a prohibition against {action}? Answer strictly "yes" or "no".',
]

UNIT_TEST_OCR_PROMPTS = [
    "Transcribe ALL visible text in this image cleanly in exact reading order. Be thorough—do not omit lines, scramble reading order, or hallucinate text.",
    "Perform a faithful, complete OCR transcription of this image in natural reading order. Preserve every readable phrase accurately.",
    "Read the entire image and output every text block in reading order with zero omissions and zero hallucinations.",
]

TABLE_LOOKUP_PROMPTS = [
    'In the table shown in this image, what is the value for row "{row}" under column "{col}"? Return ONLY the cell value.',
    'Look up row "{row}" and column "{col}" in the table. Output ONLY that cell\'s text.',
    'From the table in this image, read the cell at row "{row}", column "{col}". Return ONLY its exact content.',
]

TABLE_ADJACENT_RIGHT_PROMPTS = [
    'In the table in this image, what cell text appears immediately to the right of "{cell}" in the same row? Return ONLY that cell\'s text.',
    'Locate "{cell}" in the table and return ONLY the text of the cell directly to its right.',
]

TABLE_ADJACENT_BELOW_PROMPTS = [
    'In the table in this image, what cell text appears immediately below "{cell}" in the same column? Return ONLY that cell\'s text.',
    'Locate "{cell}" in the table and return ONLY the text of the cell directly underneath it.',
]

TABLE_RELATIONS_JSON_PROMPTS = [
    'Extract the table in this image as cell relations. Return ONLY valid JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}` mapping each data cell to its row label and column header.',
    'Parse the table into row-column-value triples and output ONLY JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
]

OCR_VERIFY_CORRECT_PROMPTS = [
    (
        "Below is a draft OCR transcription of this image. It may be completely exact, OR it may contain subtle errors "
        "(typos, swapped digits, missing/extra words or lines).\n"
        "Inspect the image carefully and return ONLY valid JSON: "
        '`{{"status": "exact" | "corrected", "corrected_text": "..."}}`. '
        "If the draft is already exact, set `status` to `\"exact\"` and keep `corrected_text` identical to the draft; "
        "otherwise set `status` to `\"corrected\"` and make only the minimal edits needed to match the image.\n\n"
        "DRAFT:\n{draft}"
    ),
    (
        "Verify the following OCR draft against the image. Either confirm it is error-free or fix only the incorrect characters/lines.\n"
        'Output ONLY JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Proofread this candidate transcript against the image. Do not rephrase valid text—apply minimal corrections only where the draft disagrees with the image.\n"
        'Return ONLY JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
]

ORIENTATION_TRAP_DIAGNOSE_PROMPTS = [
    (
        "This image may be rotated or horizontally mirrored. Inspect it (use `rotate_view` or `flip_view` if needed), "
        "determine its orientation, and transcribe all visible text in natural reading order.\n"
        'Return ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}` '
        "(where `rot90` means rotated 90° clockwise, `rot180` upside down, `rot270` 90° counter-clockwise, `mirror_h` horizontally flipped)."
    ),
    (
        "Check whether this image is upright, rotated (90°/180°/270° clockwise), or horizontally mirrored, then read all text in it.\n"
        'Output ONLY JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
]

ORIENTATION_TRAP_OCR_PROMPTS = [
    "This image may be upside-down, sideways, or mirrored. Use visual tools (`rotate_view`, `flip_view`) if helpful, and transcribe all visible text accurately.",
    "Read all text in this image regardless of its orientation or mirroring (you may rotate or flip the view to inspect it).",
]

STRICT_SCHEMA_PROMPTS = [
    "Extract all visible text from this image and return ONLY valid JSON that STRICTLY conforms to the following JSON Schema (no extra keys, exact types, exact bounds):\n```json\n{schema_json}\n```",
    "Perform structured OCR on this image. Your response MUST be valid JSON strictly satisfying this JSON Schema (`additionalProperties: false` is enforced):\n```json\n{schema_json}\n```",
    "Output ONLY a JSON object matching the exact JSON Schema below for all readable text in the image:\n```json\n{schema_json}\n```",
]


def pick_prompt(templates: list[str], rng: random.Random, **kwargs: object) -> str:
    tpl = rng.choice(templates)
    return tpl.format(**kwargs) if kwargs else tpl
