"""Diverse prompt and format-instruction templates with deterministic train/eval holdout."""
from __future__ import annotations

import random
from typing import Literal

PromptSplit = Literal["train", "eval", "all"]

# Every template list places its eval-only held-out phrasings at the end (last 2-3 entries).
# `pick_prompt(..., split="train")` never touches the held-out tail; `split="eval"` draws
# exclusively from the held-out tail so 0% of eval openings/format phrasings appear in training.

# ---- Full / Grounded / Filtered / Region / Spot / Unit-Test OCR ----

FULL_OCR_PROMPTS = [
    # Train phrasings (25)
    "Extract all visible text in this image.",
    "Transcribe every readable piece of text shown in the image in natural reading order.",
    "Read the image carefully and output all legible text.",
    "Perform complete OCR on this image without omitting any visible words or numbers.",
    "Capture all text present in the scene or document in reading order.",
    "List all readable text appearing in this image.",
    "Convert all legible text in this image into plain digital text.",
    "Copy out every visible word, number, and symbol from this image.",
    "Provide a full transcription of all readable text shown here.",
    "Recognize and write down all text visible across the entire image.",
    "Output every legible text line present in this image from start to finish.",
    "Carefully inspect the image and transcribe all readable writing.",
    "Give a verbatim transcript of all text displayed in this image.",
    "Read through the entire image and transcribe every legible line.",
    "Produce a complete text extraction for everything readable in this image.",
    "Write out all text visible in this image in its natural reading sequence.",
    "Scan the whole image and record every readable string of text.",
    "Deliver an accurate full-image OCR transcription covering all visible text.",
    "Transcribe all printed, handwritten, or displayed text visible in this image.",
    "Extract the complete textual content of this image without skipping any line.",
    "Document every readable piece of text appearing anywhere in this image.",
    "Pull all legible words and figures from this image in reading order.",
    "Read and transcribe the entire visible text content of this image.",
    "Provide an exact transcription of all legible text present in the image.",
    "Recover all readable text from this image as faithfully as possible.",
    # Eval-only held-out phrasings (3)
    "Examine the image from top to bottom and transcribe all legible text it contains.",
    "Write a complete, faithful transcript of every readable text element in this image.",
    "Collect and output all text visible across this image in natural reading order.",
]

GROUNDED_OCR_PROMPTS = [
    # Train phrasings (25)
    "Extract all visible text in this image with pixel-tight localization and structured attributes.",
    "Perform grounded OCR: transcribe every readable line and return tight spatial coordinates plus metadata.",
    "Detect, localize, and transcribe all text elements in this image with accurate coordinates.",
    "Read the full image and return structured, localized text annotations for every readable region.",
    "Locate and transcribe all visible text with precise geometry in reading order.",
    "Identify every readable text region in this image, providing both its transcription and spatial bounds.",
    "Run full layout-aware OCR on this image and output text paired with tight bounding geometry.",
    "Transcribe all legible text in this image while localizing each line accurately.",
    "Find every visible text element, read it verbatim, and report its exact position in the image.",
    "Produce grounded text annotations covering all readable content and its coordinates.",
    "Map out all visible text in this image with exact transcriptions and tight spatial coordinates.",
    "Extract every legible text line together with its precise location and requested attributes.",
    "Perform complete text detection and recognition across the entire image.",
    "Read all visible text and attach accurate geometric localization to every item.",
    "Annotate all readable text in this image with verbatim transcripts and tight coordinates.",
    "Detect all text lines in this image, transcribe each one accurately, and include their coordinates.",
    "Output a structured, spatially grounded OCR representation of all text in this image.",
    "Capture every readable string in the image along with its exact bounding geometry.",
    "Localize each visible text span and transcribe its exact content in reading order.",
    "Return full-image OCR with tight localization for every readable text line.",
    "Parse all legible text in this image into localized entries with accurate geometry.",
    "Recognize all text appearing in this image and report precise coordinates for every line.",
    "Provide a complete spatially grounded transcription of this image.",
    "Extract and localize every readable word sequence in this image in reading order.",
    "Generate tight-coordinate OCR annotations for all visible text across the image.",
    # Eval-only held-out phrasings (3)
    "Survey the entire image, read every legible text line, and pair each transcript with tight coordinates.",
    "Build a spatially grounded transcript of all visible text in this image with exact geometry.",
    "Recover every readable text element in this image alongside its accurate spatial localization.",
]

NEG_NO_TEXT_PROMPTS = [
    # Train phrasings (18)
    "Extract all visible text in this image. If there is no text, return empty output (`no_text: true` for JSON).",
    "Transcribe any readable text in this image; if the image contains no text at all, return an empty result.",
    "Read all text in the image. Do not hallucinate text if none is visible—return empty output instead.",
    "Check this image for visible text and transcribe it. Return empty output if no text exists.",
    "Inspect this image for any legible writing and transcribe it; if none is present, output an empty result.",
    "Perform OCR on this image, returning an empty output if there is no readable text.",
    "Look for visible text in this image and copy it out, or return empty output when the image has no text.",
    "Transcribe every legible word in this image; if the scene has no text, return an empty response.",
    "Extract any readable text shown here without inventing content if the image is text-free.",
    "Determine whether readable text appears in this image and transcribe it; otherwise output empty.",
    "Read any visible text in this image, leaving the output empty if no text is present.",
    "Capture all legible text in this image; return empty output (`no_text: true` for JSON) when absent.",
    "Scan this image for readable text and transcribe it, or emit an empty result if none exists.",
    "Output all visible text from this image; if there are no readable characters, return empty output.",
    "Recognize any text shown in this image and avoid fabricating text if the image contains none.",
    "Identify and transcribe any readable text in this image; return an empty result if none is found.",
    "Provide an OCR transcription if text is visible, or an empty output if the image has no text.",
    "Write down any legible text appearing in this image; if none appears, leave the result empty.",
    # Eval-only held-out phrasings (2)
    "Examine this image for legible text and transcribe it; when no text is visible, return an empty result.",
    "Extract whatever readable text appears in this image, returning empty output if the image is free of text.",
]

REGION_OCR_PROMPTS = [
    # Train phrasings (21)
    "Extract ONLY the text whose center lies inside the bounding box {box} (normalized [x0, y0, x1, y1] in [0, 1000]). Ignore text outside this box.",
    "Read only the text located within region {box} ([x0, y0, x1, y1] on a 0–1000 grid). Exclude everything outside that rectangle.",
    "Transcribe strictly the text centered inside the crop box {box} (0..1000 normalized coordinates).",
    "Focus exclusively on the area {box} ([x0, y0, x1, y1] in [0, 1000]) and transcribe the text inside it.",
    "Restrict OCR to the rectangle {box} (normalized [x0, y0, x1, y1] on 0..1000) and omit all outside text.",
    "Transcribe only the text lines centered within box {box} (0–1000 coordinates).",
    "Read the text inside bounding box {box} ([x0, y0, x1, y1], 0..1000 scale) and disregard surrounding text.",
    "Extract strictly the legible text falling inside region {box} (normalized 0–1000).",
    "Limit your transcription to text whose center sits inside {box} ([x0, y0, x1, y1] in [0, 1000]).",
    "Capture only the visible text contained in box {box} (0..1000 normalized coordinates), ignoring the rest of the image.",
    "Inspect region {box} ([x0, y0, x1, y1] on a 0–1000 scale) and transcribe every text line centered there.",
    "Perform region OCR on {box} (0..1000 normalized [x0, y0, x1, y1]); exclude all text outside this zone.",
    "Output ONLY the readable text centered inside the sub-region {box} (normalized 0..1000).",
    "Zoom in on the rectangle {box} ([x0, y0, x1, y1], 0–1000) and read all text inside it, omitting outside lines.",
    "Read strictly what is written inside the bounding region {box} (0..1000 normalized coordinates).",
    "Transcribe all legible text whose midpoint falls in {box} ([x0, y0, x1, y1] in [0, 1000]).",
    "Extract text exclusively from the window {box} (0–1000 normalized coordinates); leave out everything else.",
    "Isolate the region {box} ([x0, y0, x1, y1] on 0..1000) and transcribe only the text centered within it.",
    "Copy out only the text appearing within box {box} (normalized [x0, y0, x1, y1] in [0, 1000]).",
    "Look solely inside {box} (0–1000 normalized coordinates) and return the text centered in that box.",
    "Provide OCR strictly for the bounded area {box} ([x0, y0, x1, y1], 0..1000 scale), skipping exterior text.",
    # Eval-only held-out phrasings (3)
    "Confine your OCR to the rectangle {box} (normalized [x0, y0, x1, y1] in [0, 1000]) and transcribe only lines centered inside it.",
    "Read and output solely the legible text centered within the specified box {box} (0–1000 coordinate grid).",
    "Target only the area bounded by {box} ([x0, y0, x1, y1] on 0..1000) and omit any text outside it.",
]

FILTERED_OCR_PROMPTS = [
    # Train phrasings (20)
    "Extract ONLY {pred} from this image.",
    "Transcribe strictly {pred}, ignoring all other text in the image.",
    "Filter the visible text and return only {pred}.",
    "Read and output exclusively {pred} from this image.",
    "Select and transcribe only {pred} shown in this image.",
    "Perform filtered OCR: capture {pred} and omit all other text.",
    "Output strictly {pred} from this image without including other elements.",
    "Identify {pred} in this image and transcribe only those entries.",
    "Limit your OCR output exclusively to {pred}.",
    "Return only {pred} visible in this image, skipping everything else.",
    "Isolate and transcribe {pred} from the text present in this image.",
    "Scan the image and copy out solely {pred}.",
    "Keep only {pred} in your transcription and drop all other text.",
    "Locate {pred} in this image and transcribe nothing else.",
    "Provide an OCR transcription restricted solely to {pred}.",
    "Extract just {pred} from this image in reading order.",
    "Focus exclusively on {pred} and disregard all other text.",
    "Pull only {pred} from the image, excluding all unrelated text.",
    "Recognize and output strictly {pred} shown here.",
    "Collect only {pred} from this image and ignore the rest.",
    "Transcribe solely {pred} in reading order and exclude all other visible text.",
    # Eval-only held-out phrasings (3)
    "Confine your transcription strictly to {pred}, omitting every other text element in the image.",
    "Read this image selectively and return solely {pred}.",
]

SPOT_TEXT_PROMPTS = [
    # Train phrasings (23)
    'Locate the exact position of the text "{q}" in this image. If it does not appear, return `{{"matches": []}}`.',
    'Find where "{q}" appears in this image and return its coordinates. Return `{{"matches": []}}` if absent.',
    'Spot the text "{q}" and output its bounding geometry. If not present anywhere, return `{{"matches": []}}`.',
    'Search the image for "{q}" and localize it precisely; if missing, output `{{"matches": []}}`.',
    'Detect every occurrence of "{q}" in this image and report its coordinates, or `{{"matches": []}}` if not found.',
    'Check if "{q}" is written in this image and return its tight localization (`{{"matches": []}}` when absent).',
    'Pinpoint the location of "{q}" in this image; if it never appears, return `{{"matches": []}}`.',
    'Localize the string "{q}" within this image. Output `{{"matches": []}}` if no match exists.',
    'Scan the image for the text "{q}" and give its bounding coordinates, or `{{"matches": []}}` if absent.',
    'Identify where "{q}" is located in this image; return `{{"matches": []}}` if it is not visible.',
    'Track down "{q}" in this image and report its geometry. If it does not exist here, output `{{"matches": []}}`.',
    'Return the spatial coordinates of "{q}" in this image, or `{{"matches": []}}` if it cannot be found.',
    'Find all instances of "{q}" in this image with tight bounding geometry (`{{"matches": []}}` if none).',
    'Determine the exact bounding location of "{q}" in this image; output `{{"matches": []}}` if missing.',
    'Look through the image for "{q}" and localize every match, returning `{{"matches": []}}` if absent.',
    'Spot any occurrence of the phrase "{q}" and report its coordinates, or `{{"matches": []}}` when not present.',
    'Verify whether "{q}" appears in this image and localize it; return `{{"matches": []}}` if absent.',
    'Map the exact position of "{q}" on the image, or output `{{"matches": []}}` if no such text is visible.',
    'Give the bounding geometry for every appearance of "{q}" in this image (`{{"matches": []}}` if none).',
    'Locate "{q}" precisely in this image; when the text is absent, return `{{"matches": []}}`.',
    'Search for the exact text "{q}" and return its coordinates, or `{{"matches": []}}` if not shown.',
    'Find and bound every occurrence of "{q}" in this image; output `{{"matches": []}}` if absent.',
    'Report the coordinates where "{q}" appears in this image, returning `{{"matches": []}}` if it is absent.',
    # Eval-only held-out phrasings (3)
    'Inspect this image for "{q}" and output its tight coordinates; if it is nowhere in the image, return `{{"matches": []}}`.',
    'Determine where "{q}" is printed or written in this image and localize it (`{{"matches": []}}` if not present).',
    'Trace every occurrence of "{q}" in the image with exact bounding geometry, or `{{"matches": []}}` when missing.',
]

# ---- Classic VQA ----

# Keep "{q}" as the first quoted string in every VQA_PRESENCE template.
VQA_PRESENCE_PROMPTS = [
    # Train phrasings (20)
    'Does the text "{q}" appear in this image? Answer ONLY "yes" or "no".',
    'Is "{q}" visible anywhere in this image? Reply with "yes" or "no" only.',
    'Check whether the phrase "{q}" is present in the image. Output only "yes" or "no".',
    'Can you find "{q}" written in this image? Answer strictly "yes" or "no".',
    'Verify if "{q}" appears on the image (answer "yes" or "no").',
    'Is the string "{q}" shown anywhere in this image? Respond strictly with "yes" or "no".',
    'Does this image contain the text "{q}"? Reply ONLY "yes" or "no".',
    'Look carefully at the image: is "{q}" written anywhere on it? Answer "yes" or "no" only.',
    'Can the text "{q}" be seen in this image? Output strictly "yes" or "no".',
    'Determine whether "{q}" is visible in this image. Reply with only "yes" or "no".',
    'Does "{q}" occur anywhere in the visible text of this image? Answer ONLY "yes" or "no".',
    'Tell me whether "{q}" appears in this image—respond with "yes" or "no" only.',
    'Scan this image for "{q}". Is it present? Answer strictly "yes" or "no".',
    'Is "{q}" printed, typed, or written anywhere in this image? Reply ONLY "yes" or "no".',
    'Would you find "{q}" if you read all text in this image? Answer "yes" or "no" only.',
    'Confirm whether the text "{q}" is shown in this image. Output ONLY "yes" or "no".',
    'Is there an occurrence of "{q}" in this image? Respond solely with "yes" or "no".',
    'Check this image for the exact text "{q}" and answer strictly "yes" or "no".',
    'Does the phrase "{q}" show up in this image? Reply ONLY "yes" or "no".',
    'Is "{q}" part of the readable text in this image? Answer ONLY "yes" or "no".',
    'Look over the text in this image: does "{q}" appear anywhere? Answer strictly "yes" or "no".',
    # Eval-only held-out phrasings (3)
    'Inspect the image and state whether "{q}" is present in its text. Output ONLY "yes" or "no".',
    'Does any visible text in this image include "{q}"? Respond strictly with "yes" or "no".',
]

VQA_COUNT_PROMPTS = [
    # Train phrasings (12)
    "How many {noun} are visible in this image? Answer with a single integer only.",
    "Count the total number of {noun} in this image. Return only the integer.",
    "Give the exact count of {noun} shown in the image as a single number.",
    "What is the number of {noun} appearing in this image? Respond with an integer only.",
    "How many {noun} appear in this image in total? Output only an integer.",
    "Tally all {noun} visible in this image and reply with just the integer.",
    "Determine the total count of {noun} in this image. Integer only.",
    "Count every {noun} shown here and return a single integer.",
    "Report the exact number of {noun} present in this image (integer only).",
    "What is the total count of {noun} visible across this image? Single integer only.",
    "Find how many {noun} are displayed in this image. Reply with one integer.",
    "Enumerate the {noun} in this image and output ONLY their total count.",
    # Eval-only held-out phrasings (2)
    "Inspect the image and report how many {noun} it contains as a single integer.",
    "State the exact count of visible {noun} in this image using one integer only.",
]

VQA_READING_ORDER_FIRST_PROMPTS = [
    # Train phrasings (12)
    "What is the first readable text line in natural reading order in this image? Return ONLY that exact line.",
    "Transcribe the very first line of text you would read in this image. Output only that line.",
    "Which text line comes first in reading order? Return ONLY the exact text of that line.",
    "Read the opening (first) text line of this image and return it verbatim.",
    "What line of text appears at the very beginning of reading order here? Output ONLY that line.",
    "Copy out the initial readable text line in this image. Return nothing else.",
    "Identify the first line of text in natural reading sequence and return it verbatim.",
    "What is the leading readable line of text in this image? Output ONLY its exact content.",
    "Return ONLY the exact text of the opening line in reading order in this image.",
    "Give the very first readable line shown in this image verbatim, with no extra text.",
    "Which readable line starts the text in this image? Output ONLY that line.",
    "Provide verbatim the first text line encountered in natural reading order.",
    # Eval-only held-out phrasings (2)
    "Locate the earliest line in natural reading order in this image and return ONLY its exact text.",
    "State verbatim the first legible text line that begins reading order in this image.",
]

VQA_READING_ORDER_LAST_PROMPTS = [
    # Train phrasings (12)
    "What is the last readable text line in natural reading order in this image? Return ONLY that exact line.",
    "Transcribe the final line of text in reading order in this image. Output only that line.",
    "Which text line appears last in reading order? Return ONLY its exact text.",
    "Read the closing (last) text line of this image and return it verbatim.",
    "What line of text sits at the very end of reading order here? Output ONLY that line.",
    "Copy out the concluding readable text line in this image. Return nothing else.",
    "Identify the last line of text in natural reading sequence and return it verbatim.",
    "What is the trailing readable line of text in this image? Output ONLY its exact content.",
    "Return ONLY the exact text of the final line in reading order in this image.",
    "Give the very last readable line shown in this image verbatim, with no extra text.",
    "Which readable line ends the text in this image? Output ONLY that line.",
    "Provide verbatim the final text line encountered in natural reading order.",
    # Eval-only held-out phrasings (2)
    "Locate the last line in natural reading order in this image and return ONLY its exact text.",
    "State verbatim the final legible text line that concludes reading order in this image.",
]

VQA_SPATIAL_BELOW_PROMPTS = [
    # Train phrasings (12)
    'What text line appears directly below "{anchor}" in this image? Return ONLY that text line.',
    'Look immediately underneath "{anchor}". What line of text is written there? Output ONLY that line.',
    'Find "{anchor}" and transcribe the line situated directly below it. Return ONLY that line.',
    'Which line sits right under "{anchor}"? Return ONLY the exact text.',
    'Read the text line immediately beneath "{anchor}" in this image. Output ONLY that line.',
    'Locate "{anchor}" in the image; what is the very next line directly below it? Return ONLY that line.',
    'What is written on the line immediately following underneath "{anchor}"? Exact line only.',
    'Directly below "{anchor}", what text line is shown? Return ONLY its verbatim text.',
    'Identify the text line positioned right below "{anchor}" and output ONLY that line.',
    'Transcribe solely the line appearing immediately under "{anchor}" in this image.',
    'Find the line just beneath "{anchor}" and return ONLY its exact text.',
    'Which text line lies directly underneath "{anchor}" here? Return ONLY that line.',
    # Eval-only held-out phrasings (2)
    'Check the space right below "{anchor}" and return ONLY the text line printed there.',
    'Give ONLY the verbatim text line located immediately beneath "{anchor}" in this image.',
]

VQA_SPATIAL_ABOVE_PROMPTS = [
    # Train phrasings (12)
    'What text line appears directly above "{anchor}" in this image? Return ONLY that text line.',
    'Look immediately above "{anchor}". What line of text is written there? Output ONLY that line.',
    'Find "{anchor}" and transcribe the line situated directly above it. Return ONLY that line.',
    'Which line sits right over "{anchor}"? Return ONLY the exact text.',
    'Read the text line immediately above "{anchor}" in this image. Output ONLY that line.',
    'Locate "{anchor}" in the image; what line sits directly overhead? Return ONLY that line.',
    'What is written on the line directly preceding above "{anchor}"? Exact line only.',
    'Directly above "{anchor}", what text line is shown? Return ONLY its verbatim text.',
    'Identify the text line positioned right above "{anchor}" and output ONLY that line.',
    'Transcribe solely the line appearing immediately over "{anchor}" in this image.',
    'Find the line just above "{anchor}" and return ONLY its exact text.',
    'Which text line lies directly above "{anchor}" here? Return ONLY that line.',
    # Eval-only held-out phrasings (2)
    'Check the space right above "{anchor}" and return ONLY the text line printed there.',
    'Give ONLY the verbatim text line located immediately above "{anchor}" in this image.',
]

VQA_COLOR_PROMPTS = [
    # Train phrasings (10)
    'What is the primary color of the text "{txt}"? Answer with a hex code (e.g. #FF0000) or basic color name.',
    'Identify the main ink/foreground color used for "{txt}" (hex code like #1A2B3C or basic color name).',
    'What color is the text "{txt}" rendered in? Reply with a hex color or simple color name.',
    'Determine the foreground color of "{txt}" in this image (provide a hex code or basic color name).',
    'In what color is "{txt}" printed or displayed? Answer using a hex code or basic color name.',
    'Report the primary lettering color of "{txt}" (hex code such as #000000 or simple color name).',
    'What color are the characters in "{txt}"? Output a hex color or basic color name.',
    'State the main text color of "{txt}" in this image (hex value or standard color name).',
    'Look at "{txt}": what is its primary foreground color? Reply with a hex code or color name.',
    'Give the color of the text "{txt}" as a hex code or basic color name.',
    # Eval-only held-out phrasings (2)
    'Inspect the lettering of "{txt}" and name its dominant color (hex code or basic color name).',
    'Specify the primary ink or display color of "{txt}" using a hex value or basic color name.',
]

VQA_SCRIPT_PROMPTS = [
    # Train phrasings (10)
    'What ISO-15924 script code (e.g. Latn, Cyrl, Arab, Hans, Hant, Jpan, Deva) is used for "{txt}"? Answer with the 4-letter code only.',
    'Identify the 4-letter ISO-15924 writing script of "{txt}" (e.g., Latn, Cyrl, Arab, Hans, Hant, Deva). Code only.',
    'Return ONLY the ISO-15924 script code for the text "{txt}".',
    'Which 4-letter ISO-15924 script (such as Latn, Arab, Cyrl, Hans, Hant, Jpan, Deva) is "{txt}" written in? Code only.',
    'Classify the writing system of "{txt}" using its 4-letter ISO-15924 code. Output the code only.',
    'Provide ONLY the ISO-15924 script tag for "{txt}" (e.g. Latn, Cyrl, Arab, Deva).',
    'What writing script (4-letter ISO-15924 code) is used to write "{txt}"? Respond with the code only.',
    'Give the ISO-15924 script identifier for "{txt}" with no additional commentary.',
    'Determine the 4-letter ISO-15924 script code of "{txt}". Return ONLY that code.',
    'State the ISO-15924 script tag corresponding to "{txt}". Code only.',
    # Eval-only held-out phrasings (2)
    'Inspect "{txt}" and output ONLY its 4-letter ISO-15924 script code.',
    'Name the writing script of "{txt}" strictly as a 4-letter ISO-15924 code.',
]

VQA_LANGUAGE_PROMPTS = [
    # Train phrasings (10)
    'What BCP-47 language code (e.g. en, de, ja, zh-Hant, ar) is "{txt}" written in? Answer with the code only.',
    'Identify the language of "{txt}" using its BCP-47 code (e.g. en, fr, ru, zh-Hans). Output the code only.',
    'Return ONLY the BCP-47 language tag for "{txt}".',
    'Which BCP-47 language code (such as en, es, de, ja, ar, zh-Hans) corresponds to "{txt}"? Code only.',
    'Classify the language of "{txt}" and reply strictly with its BCP-47 tag.',
    'Provide ONLY the BCP-47 language code for the text "{txt}".',
    'What language is "{txt}" written in? Respond with ONLY its BCP-47 code.',
    'Give the BCP-47 language identifier for "{txt}" with no extra words.',
    'Determine the BCP-47 language tag of "{txt}". Return ONLY that code.',
    'State the BCP-47 language code matching "{txt}". Code only.',
    # Eval-only held-out phrasings (2)
    'Inspect "{txt}" and output ONLY its BCP-47 language code.',
    'Identify the language of "{txt}" strictly as a BCP-47 tag.',
]

# ---- Grounded VQA & Unanswerable / Abstention ----

VQA_GROUNDED_PROMPTS = [
    # Train phrasings (23)
    '{question}\nReturn ONLY valid JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` where `evidence_box` is the tight [0, 1000] bounding box of the text supporting your answer.',
    '{question}\nProvide both the answer and its visual provenance as JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (normalized 0–1000 coordinates).',
    '{question}\nRespond strictly with JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`, locating the exact text evidence in [0, 1000] coordinates.',
    '{question}\nOutput ONLY a JSON object `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` with `evidence_box` tightly enclosing the supporting text on a 0..1000 grid.',
    'Answer the question and ground it visually: {question}\nFormat strictly as JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (0–1000 normalized).',
    '{question}\nReturn a single JSON object containing `answer` and the supporting `evidence_box` (`[x0, y0, x1, y1]` in `[0, 1000]`): `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`.',
    'Based on this image: {question}\nReply ONLY with valid JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` where `evidence_box` uses 0..1000 normalized coordinates.',
    '{question}\nGive the exact answer alongside its tight supporting box in `[0, 1000]` coordinates as JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`.',
    'Inspect the image to answer: {question}\nEmit ONLY JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (normalized 0–1000 bounding box).',
    '{question}\nYour entire response must be valid JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`, with `evidence_box` normalized to [0, 1000].',
    'Read the image carefully: {question}\nOutput strictly JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` pinning the evidence text on a 0..1000 scale.',
    '{question}\nProvide the answer and tight bounding box `[x0, y0, x1, y1]` (0–1000) of the text evidence as JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`.',
    'Grounded QA task: {question}\nReturn ONLY valid JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (`evidence_box` in [0, 1000]).',
    '{question}\nReport both the textual answer and its exact 0..1000 bounding box in JSON format: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`.',
    'Locate the evidence in the image and answer: {question}\nReturn ONLY JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (0–1000 grid).',
    '{question}\nFormat your output strictly as `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` using 0..1000 normalized coordinates for `evidence_box`.',
    'Using only the image text, answer: {question}\nRespond with ONLY valid JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (tight [0, 1000] box).',
    '{question}\nReturn JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` with no extra prose, where `evidence_box` bounds the supporting text in [0, 1000].',
    'Find the answer and its source box: {question}\nOutput ONLY valid JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (normalized 0–1000).',
    '{question}\nDeliver ONLY a JSON object `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` specifying the answer and tight 0..1000 evidence coordinates.',
    'Check the image and respond to: {question}\nUse ONLY JSON format `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` with 0–1000 box coordinates.',
    '{question}\nAnswer with visual grounding—return ONLY JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (`evidence_box` on 0..1000 scale).',
    'Examine the image to answer: {question}\nReturn strictly `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` where `evidence_box` is the tight 0–1000 box of the supporting line.',
    # Eval-only held-out phrasings (3)
    'Consult the image for this question: {question}\nOutput strictly valid JSON `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` with the supporting box in 0..1000 coordinates.',
    '{question}\nSupply the answer paired with its tight 0–1000 provenance box in pure JSON: `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}`.',
    'Resolve the question from the image and cite its box: {question}\nEmit ONLY `{{"answer": "...", "evidence_box": [x0, y0, x1, y1]}}` (normalized [0, 1000]).',
]

# Keep "region {box}" intact in every template for compatibility with grounded-region checks.
VQA_GROUNDED_REGION_QUESTIONS = [
    # Train phrasings (12)
    "What exact text line appears inside the region {box} (normalized 0..1000)?",
    "Transcribe the single text line located inside region {box} (0–1000 coordinates).",
    "Which exact text line is written within region {box} (normalized [0, 1000])?",
    "Read verbatim the text line contained in region {box} (0..1000 grid).",
    "What line of text is shown inside region {box} (0–1000 normalized)?",
    "Give the exact text of the line inside region {box} (normalized 0..1000).",
    "Identify the verbatim text line situated within region {box} (0..1000 scale).",
    "Look inside region {box} (normalized 0..1000): what exact text line appears there?",
    "Copy out the text line falling inside region {box} (0–1000 normalized coordinates).",
    "What is the exact text line printed inside region {box} (0..1000 coordinates)?",
    "Extract verbatim the text line inside region {box} (normalized [0, 1000]).",
    "Read the exact line of text found within region {box} (0–1000 grid).",
    # Eval-only held-out phrasings (2)
    "Inspect region {box} (normalized 0..1000) and transcribe the exact text line inside it.",
    "State verbatim the text line appearing inside region {box} (0–1000 coordinate grid).",
]

VQA_GROUNDED_FIRST_QUESTIONS = [
    # Train phrasings (6)
    "What is the first readable text line in this image?",
    "Which readable line appears first in natural reading order in this image?",
    "Transcribe the opening readable text line shown in this image.",
    "What text line begins the reading order of this image?",
    "Read the very first legible line in this image.",
    "Which line of text comes first in this image?",
    # Eval-only held-out phrasings (2)
    "Locate and transcribe the initial readable text line of this image.",
    "What is the earliest readable line in natural reading order here?",
]

VQA_GROUNDED_LAST_QUESTIONS = [
    # Train phrasings (6)
    "What is the last readable text line in this image?",
    "Which readable line appears last in natural reading order in this image?",
    "Transcribe the closing readable text line shown in this image.",
    "What text line ends the reading order of this image?",
    "Read the very last legible line in this image.",
    "Which line of text comes last in this image?",
    # Eval-only held-out phrasings (2)
    "Locate and transcribe the final readable text line of this image.",
    "What is the concluding readable line in natural reading order here?",
]

VQA_GROUNDED_BELOW_QUESTIONS = [
    # Train phrasings (6)
    'What text line appears directly below "{anchor}"?',
    'Which line of text sits immediately underneath "{anchor}"?',
    'What is written on the line right below "{anchor}"?',
    'Transcribe the line positioned directly beneath "{anchor}".',
    'Look directly under "{anchor}"—what text line is there?',
    'Read the text line immediately below "{anchor}".',
    # Eval-only held-out phrasings (2)
    'Identify the line of text located straight below "{anchor}".',
    'What exact line lies directly beneath "{anchor}" in this image?',
]

VQA_GROUNDED_LINE_LOOKUP_QUESTIONS = [
    # Train phrasings (14)
    'What is the full text line containing "{cue}" in this image?',
    'Transcribe the entire text line that includes "{cue}".',
    'Find "{cue}" in this image and return the complete line containing it.',
    'Which full line of text in this image contains the token "{cue}"?',
    'Locate the line featuring "{cue}" and read the entire line verbatim.',
    'Read out the complete text line where "{cue}" appears.',
    'What full line of text includes "{cue}" in this image?',
    'Copy the entire line of text containing "{cue}" from this image.',
    'In this image, what is the complete line that contains "{cue}"?',
    'Look for "{cue}" and transcribe the full text line it belongs to.',
    'Give the full text of the line in which "{cue}" appears.',
    'Extract the entire text line holding "{cue}" from this image.',
    'Which complete line in this image includes "{cue}"?',
    'Return the full verbatim line containing "{cue}" in this image.',
    # Eval-only held-out phrasings (2)
    'Search the image for "{cue}" and transcribe the full line in which it appears.',
    'Provide the complete text line that contains "{cue}" in this image.',
]

VQA_UNANSWERABLE_PROMPTS = [
    # Train phrasings (18)
    'Question: {question}\nIf the requested information is NOT present in the image, respond with ONLY "UNANSWERABLE". Do not guess or fabricate.',
    '{question}\nAnswer concisely if visible in the image; otherwise reply strictly "UNANSWERABLE".',
    'Based solely on the text visible in this image: {question}\nIf this cannot be determined from the image, output ONLY "UNANSWERABLE".',
    '{question}\nOnly answer if explicitly supported by the image text. If missing, output "UNANSWERABLE".',
    'Answer strictly from what is shown in the image: {question}\nReply ONLY "UNANSWERABLE" if the image lacks this information.',
    '{question}\nIf you can verify the answer from the image, return it concisely; if not, output ONLY "UNANSWERABLE".',
    'Check the image for the answer to: {question}\nWhen the information is absent, respond strictly with "UNANSWERABLE".',
    '{question}\nDo not speculate: give the answer if present in the image, or reply ONLY "UNANSWERABLE".',
    'Using only visible evidence in this image, answer: {question}\nIf unverified or missing, return ONLY "UNANSWERABLE".',
    '{question}\nProvide the exact answer if shown here; otherwise output strictly "UNANSWERABLE".',
    'Inspect the image carefully: {question}\nIf the requested detail is not shown, answer ONLY "UNANSWERABLE".',
    '{question}\nRespond with the answer only when directly visible in the image; else output "UNANSWERABLE".',
    'From the image alone: {question}\nOutput ONLY "UNANSWERABLE" if the image does not contain this information.',
    '{question}\nGive the concise answer if visible, or "UNANSWERABLE" if it cannot be found in the image.',
    'Answer the following without guessing: {question}\nIf absent from the image, return strictly "UNANSWERABLE".',
    '{question}\nState the answer if clearly shown in this image; if not present, reply ONLY "UNANSWERABLE".',
    'Verify against the image text: {question}\nReturn ONLY "UNANSWERABLE" when no supporting text appears.',
    '{question}\nReturn the exact value from the image, or strictly "UNANSWERABLE" if missing.',
    # Eval-only held-out phrasings (2)
    'Consult only the text visible in this image: {question}\nIf the answer does not appear, respond strictly "UNANSWERABLE".',
    '{question}\nAnswer verbatim if supported by the image; otherwise emit ONLY "UNANSWERABLE".',
]

VQA_UNANSWERABLE_JSON_PROMPTS = [
    # Train phrasings (14)
    '{question}\nReturn ONLY valid JSON: `{{"answerable": bool, "answer": string | null}}`. Set `answerable` to `false` and `answer` to `null` if the image does not contain this information.',
    'Answer strictly from the image: {question}\nOutput JSON `{{"answerable": bool, "answer": string | null}}` (use `answerable: false, answer: null` when absent).',
    'Check whether the image answers: {question}\nReply ONLY with JSON `{{"answerable": bool, "answer": string | null}}` (`false`/`null` if missing).',
    '{question}\nRespond strictly in JSON `{{"answerable": bool, "answer": string | null}}`; do not guess—set `answerable` to `false` and `answer` to `null` if absent.',
    'Based only on this image: {question}\nEmit valid JSON `{{"answerable": bool, "answer": string | null}}` (`answerable: false, answer: null` when not shown).',
    '{question}\nProvide ONLY JSON `{{"answerable": bool, "answer": string | null}}`, setting `answerable` to `false` and `answer` to `null` if unanswerable from the image.',
    'Verify from the image text: {question}\nReturn JSON `{{"answerable": bool, "answer": string | null}}` (use `false` and `null` when missing).',
    '{question}\nFormat your entire reply as JSON `{{"answerable": bool, "answer": string | null}}` (`false`/`null` if the image lacks the answer).',
    'Inspect the image: {question}\nOutput strictly `{{"answerable": bool, "answer": string | null}}` with `answerable: false, answer: null` if absent.',
    '{question}\nReturn a JSON object `{{"answerable": bool, "answer": string | null}}` reflecting whether the image supports an answer (`false`/`null` if not).',
    'Using only what is written in the image: {question}\nRespond ONLY with `{{"answerable": bool, "answer": string | null}}`.',
    '{question}\nEmit ONLY valid JSON `{{"answerable": bool, "answer": string | null}}`; mark `answerable: false` and `answer: null` when absent.',
    'Determine if this can be answered from the image: {question}\nReply strictly with `{{"answerable": bool, "answer": string | null}}`.',
    '{question}\nGive ONLY JSON `{{"answerable": bool, "answer": string | null}}` (set `false` and `null` if not present in the image).',
    # Eval-only held-out phrasings (2)
    'Evaluate strictly from the image: {question}\nReturn ONLY valid JSON `{{"answerable": bool, "answer": string | null}}` (`false`/`null` when unsupported).',
    '{question}\nAnswer in pure JSON `{{"answerable": bool, "answer": string | null}}`, using `answerable: false` and `answer: null` if the image does not show it.',
]

# ---- Numeric & Rule Logic ----

NUMERIC_SUM_PROMPTS = [
    # Train phrasings (8)
    "Add up all {label} values visible in this image ({items_hint}). Return ONLY the final numeric total.",
    "What is the sum of the {label} shown in this image ({items_hint})? Output ONLY the number.",
    "Calculate the combined total of the {label} ({items_hint}) visible in the image. Numeric answer only.",
    "Compute the sum of all {label} listed in this image ({items_hint}). Reply with ONLY the number.",
    "Total all {label} values appearing in this image ({items_hint}) and output ONLY the final number.",
    "Find the sum of the {label} ({items_hint}) displayed here. Return ONLY the numeric result.",
    "What do all {label} in this image ({items_hint}) add up to? Output ONLY the number.",
    "Sum every {label} shown in this image ({items_hint}) and return ONLY the numeric total.",
    # Eval-only held-out phrasings (2)
    "Combine all {label} figures shown in this image ({items_hint}) and state ONLY their numeric sum.",
    "Add together the {label} ({items_hint}) visible here; reply with ONLY the final number.",
]

NUMERIC_DIFF_PROMPTS = [
    # Train phrasings (8)
    "What is the difference between the largest and smallest {label} shown in this image? Return ONLY the non-negative number.",
    "Subtract the lowest {label} from the highest {label} visible in this image. Output ONLY the number.",
    "Find the numerical range (max minus min) of the {label} in this image. Return ONLY the number.",
    "Compute the spread between the maximum and minimum {label} visible here. Output ONLY the number.",
    "How much larger is the highest {label} than the lowest {label} in this image? Return ONLY the number.",
    "Calculate max minus min across all {label} shown in this image. Numeric answer only.",
    "Determine the difference between the top and bottom {label} values in this image. Output ONLY the number.",
    "What is the gap between the greatest and least {label} displayed here? Return ONLY the number.",
    # Eval-only held-out phrasings (2)
    "Take the largest {label} in this image and subtract the smallest; return ONLY the non-negative number.",
    "Report the numeric difference from minimum to maximum {label} shown in this image (number only).",
]

NUMERIC_MAX_PROMPTS = [
    # Train phrasings (8)
    "What is the largest {label} value shown in this image? Return ONLY the number.",
    "Identify the maximum {label} visible in the image. Numeric value only.",
    "Among all {label} in this image, what is the highest value? Return ONLY the number.",
    "Find the greatest {label} printed in this image. Output ONLY the number.",
    "Which {label} shown here is the largest? Return ONLY its numeric value.",
    "Report the highest {label} figure visible in this image (number only).",
    "Determine the maximum {label} displayed in this image. Return ONLY the number.",
    "What is the peak {label} value appearing in this image? Output ONLY the number.",
    # Eval-only held-out phrasings (2)
    "Inspect all {label} in this image and output ONLY the largest numeric value.",
    "State ONLY the maximum {label} number present in this image.",
]

NUMERIC_MIN_PROMPTS = [
    # Train phrasings (8)
    "What is the smallest {label} value shown in this image? Return ONLY the number.",
    "Identify the minimum {label} visible in the image. Numeric value only.",
    "Among all {label} in this image, what is the lowest value? Return ONLY the number.",
    "Find the least {label} printed in this image. Output ONLY the number.",
    "Which {label} shown here is the smallest? Return ONLY its numeric value.",
    "Report the lowest {label} figure visible in this image (number only).",
    "Determine the minimum {label} displayed in this image. Return ONLY the number.",
    "What is the smallest {label} figure appearing in this image? Output ONLY the number.",
    # Eval-only held-out phrasings (2)
    "Inspect all {label} in this image and output ONLY the smallest numeric value.",
    "State ONLY the minimum {label} number present in this image.",
]

NUMERIC_COUNT_ABOVE_PROMPTS = [
    # Train phrasings (8)
    "How many {label} values in this image are strictly greater than {thresh}? Return ONLY an integer.",
    "Count how many {label} shown in the image exceed {thresh}. Output a single integer.",
    "How many {label} visible here are above {thresh}? Reply with ONLY an integer.",
    "Tally the number of {label} in this image strictly exceeding {thresh}. Single integer only.",
    "Determine how many {label} printed in this image are greater than {thresh}. Integer only.",
    "Count all {label} values larger than {thresh} in this image and return ONLY the integer.",
    "What is the count of {label} shown here that are strictly above {thresh}? Integer only.",
    "Find how many {label} figures in this image surpass {thresh}. Output ONLY one integer.",
    # Eval-only held-out phrasings (2)
    "Check every {label} in this image and return ONLY the integer count strictly above {thresh}.",
    "State as a single integer how many visible {label} exceed {thresh}.",
]

RULE_TIME_PROMPTS = [
    # Train phrasings (8)
    'According to the hours/schedule shown in this image, does it apply at {query_time}? Answer ONLY "yes" or "no".',
    'Based on the posted times in this image, is {query_time} within the stated hours? Reply ONLY "yes" or "no".',
    'Check the schedule/time range in this image: would {query_time} fall inside the stated hours? Answer "yes" or "no".',
    'Looking at the time range posted in this image, does {query_time} lie inside it? Output ONLY "yes" or "no".',
    'Is {query_time} covered by the hours shown in this image? Respond strictly "yes" or "no".',
    'Does {query_time} fall within the posted schedule shown here? Answer ONLY "yes" or "no".',
    'Verify against the stated hours in this image: is {query_time} inside the time window? Reply ONLY "yes" or "no".',
    'Going by the times listed in this image, does the schedule include {query_time}? Answer strictly "yes" or "no".',
    # Eval-only held-out phrasings (2)
    'Inspect the posted hours in this image and answer ONLY "yes" or "no": is {query_time} within the stated range?',
    'Would {query_time} be inside the hours printed in this image? Output strictly "yes" or "no".',
]

RULE_LIMIT_PROMPTS = [
    # Train phrasings (8)
    'According to the limit posted in this image, is {query_val} {unit} within the allowed limit? Answer ONLY "yes" or "no".',
    'Based on the sign/document, would {query_val} {unit} comply with the stated limit? Reply ONLY "yes" or "no".',
    'Does {query_val} {unit} obey the posted limit in this image? Output strictly "yes" or "no".',
    'Check the limit printed in this image: is {query_val} {unit} permitted? Answer ONLY "yes" or "no".',
    'Would {query_val} {unit} satisfy the limit shown in this image? Reply ONLY "yes" or "no".',
    'Going by the restriction in this image, is {query_val} {unit} allowed? Answer strictly "yes" or "no".',
    'Verify against the stated limit here: does {query_val} {unit} stay within the rule? Output ONLY "yes" or "no".',
    'Is {query_val} {unit} acceptable under the limit posted in this image? Answer ONLY "yes" or "no".',
    # Eval-only held-out phrasings (2)
    'Inspect the posted limit in this image and answer ONLY "yes" or "no": is {query_val} {unit} compliant?',
    'Does {query_val} {unit} meet the limit printed in this image? Respond strictly "yes" or "no".',
]

RULE_PROHIBITION_PROMPTS = [
    # Train phrasings (8)
    'Does the sign/notice in this image explicitly prohibit {action}? Answer ONLY "yes" or "no".',
    'According to the posted text in this image, is {action} explicitly forbidden here? Reply ONLY "yes" or "no".',
    'Does this image state a prohibition against {action}? Answer strictly "yes" or "no".',
    'Is {action} expressly banned by the text shown in this image? Output ONLY "yes" or "no".',
    'Check the sign or notice in this image: does it forbid {action}? Answer ONLY "yes" or "no".',
    'Does the posted wording in this image explicitly disallow {action}? Reply strictly "yes" or "no".',
    'Is there an explicit ban on {action} stated in this image? Answer ONLY "yes" or "no".',
    'According to this image, is {action} expressly prohibited? Output ONLY "yes" or "no".',
    # Eval-only held-out phrasings (2)
    'Inspect the notice in this image and answer ONLY "yes" or "no": does it explicitly forbid {action}?',
    'Does any posted rule in this image explicitly prohibit {action}? Respond strictly "yes" or "no".',
]

# ---- Unit-Test OCR, Tables, Verify/Correct, Orientation, Strict Schema ----

UNIT_TEST_OCR_PROMPTS = [
    # Train phrasings (23)
    "Transcribe ALL visible text in this image cleanly in exact reading order. Be thorough—do not omit lines, scramble reading order, or hallucinate text.",
    "Perform a faithful, complete OCR transcription of this image in natural reading order. Preserve every readable phrase accurately.",
    "Read the entire image and output every text block in reading order with zero omissions and zero hallucinations.",
    "Produce a high-accuracy full transcription of all text in this image, keeping exact reading order and leaving nothing out.",
    "Copy every readable text line in this image in strict reading order without adding or dropping words.",
    "Extract all text shown in this image completely and accurately in its natural sequence.",
    "Provide a thorough verbatim OCR readout of this image, preserving all lines and their correct reading order.",
    "Transcribe every visible word and line in this image faithfully—no skipped lines, no invented text, no reordered blocks.",
    "Read all text across this image carefully and output it cleanly in proper reading order.",
    "Give an exact, complete transcription of all legible text in this image while maintaining natural reading order.",
    "Capture every readable phrase in this image in true reading order without omissions or fabrications.",
    "Deliver a complete, clean OCR transcript of this image that preserves every legible line in sequence.",
    "Scan the whole image and transcribe all visible text accurately, preserving exact reading order.",
    "Write out all legible text from this image in natural reading order with full completeness and accuracy.",
    "Perform careful full-page OCR on this image so every visible line is present and properly ordered.",
    "Recover all visible text in this image verbatim in natural reading order, avoiding both omissions and hallucinations.",
    "Transcribe the complete textual content of this image cleanly in its original reading sequence.",
    "Output all readable text in this image with high fidelity, keeping every line intact and in reading order.",
    "Read through the entire image and transcribe every legible line cleanly without dropping or inventing text.",
    "Provide a complete and faithful OCR readout of all visible text in proper reading order.",
    "Extract every readable line of text from this image in order, with no missing content and no made-up text.",
    "Create an accurate, exhaustive text transcript of this image following natural reading order.",
    "Transcribe all visible writing in this image thoroughly, keeping reading order intact and omitting nothing legible.",
    # Eval-only held-out phrasings (3)
    "Inspect the entire image and produce a verbatim, properly ordered OCR transcript with zero omissions or invented text.",
    "Read every legible block in this image in natural reading order and transcribe it completely and faithfully.",
    "Deliver a thorough, hallucination-free transcription of all visible text in this image in exact reading sequence.",
]

TABLE_LOOKUP_PROMPTS = [
    # Train phrasings (8)
    'In the table shown in this image, what is the value for row "{row}" under column "{col}"? Return ONLY the cell value.',
    'Look up row "{row}" and column "{col}" in the table. Output ONLY that cell\'s text.',
    'From the table in this image, read the cell at row "{row}", column "{col}". Return ONLY its exact content.',
    'Find the intersection of row "{row}" and column "{col}" in the table and return ONLY its value.',
    'What is written in the table cell for row "{row}", column "{col}"? Output ONLY that cell\'s text.',
    'Check the table in this image: what entry appears under "{col}" in row "{row}"? Return ONLY the cell value.',
    'Locate row "{row}" in the table and read the value under column "{col}". Return ONLY that value.',
    'Give ONLY the exact cell content at row "{row}" and column "{col}" of the table.',
    # Eval-only held-out phrasings (2)
    'Inspect the table and return ONLY the cell entry corresponding to row "{row}" and column "{col}".',
    'Read solely the value found at column "{col}" of row "{row}" in this table.',
]

TABLE_ADJACENT_RIGHT_PROMPTS = [
    # Train phrasings (8)
    'In the table in this image, what cell text appears immediately to the right of "{cell}" in the same row? Return ONLY that cell\'s text.',
    'Locate "{cell}" in the table and return ONLY the text of the cell directly to its right.',
    'Find the cell "{cell}" in this table; what is written in the next cell to the right? Output ONLY that text.',
    'In the same row of the table, what cell sits immediately right of "{cell}"? Return ONLY its content.',
    'Look one column to the right of "{cell}" in the table and return ONLY that cell\'s text.',
    'What is the value of the table cell directly adjacent on the right of "{cell}"? Return ONLY that text.',
    'Read ONLY the cell immediately following "{cell}" to the right in the same table row.',
    'Which text appears in the cell just to the right of "{cell}" in this table? Output ONLY that cell.',
    # Eval-only held-out phrasings (2)
    'Check the table cell right next to "{cell}" on its right side and return ONLY its text.',
    'Give ONLY the verbatim content of the cell immediately right of "{cell}" in the same row.',
]

TABLE_ADJACENT_BELOW_PROMPTS = [
    # Train phrasings (8)
    'In the table in this image, what cell text appears immediately below "{cell}" in the same column? Return ONLY that cell\'s text.',
    'Locate "{cell}" in the table and return ONLY the text of the cell directly underneath it.',
    'Find the cell "{cell}" in this table; what is written in the next cell below it? Output ONLY that text.',
    'In the same column of the table, what cell sits immediately beneath "{cell}"? Return ONLY its content.',
    'Look one row down from "{cell}" in the table and return ONLY that cell\'s text.',
    'What is the value of the table cell directly below "{cell}"? Return ONLY that text.',
    'Read ONLY the cell immediately underneath "{cell}" in the same table column.',
    'Which text appears in the cell just below "{cell}" in this table? Output ONLY that cell.',
    # Eval-only held-out phrasings (2)
    'Check the table cell right underneath "{cell}" in the same column and return ONLY its text.',
    'Give ONLY the verbatim content of the cell immediately below "{cell}" in this table.',
]

TABLE_RELATIONS_JSON_PROMPTS = [
    # Train phrasings (8)
    'Extract the table in this image as cell relations. Return ONLY valid JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}` mapping each data cell to its row label and column header.',
    'Parse the table into row-column-value triples and output ONLY JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Convert the table shown here into structured cell relations. Emit ONLY valid JSON `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Read every data cell in the table together with its row header and column header, returning ONLY JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Represent the table as a JSON list of `{{"row", "col", "value"}}` mappings: return ONLY `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Extract all row-column-value cell relations from the table in this image as pure JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Structure the table cells by their row and column headers and output strictly JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Transcribe the table into relational triples and return ONLY valid JSON `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    # Eval-only held-out phrasings (2)
    'Inspect the table and serialize every data cell with its row and column labels as pure JSON: `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
    'Map each table cell to its row and column header and output strictly `{{"relations": [{{"row": "...", "col": "...", "value": "..."}}]}}`.',
]

OCR_VERIFY_CORRECT_PROMPTS = [
    # Train phrasings (21)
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
    (
        "Compare the candidate OCR output below with the actual image. Confirm it as `\"exact\"` if completely right, or return `\"corrected\"` with minimal fixes.\n"
        'Emit ONLY valid JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Audit this draft OCR transcription line by line against the image. Keep accurate text untouched and repair any mistakes.\n"
        'Respond strictly with JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Check the draft text below against what is visibly written in the image. Watch for typos, wrong numbers, or dropped words.\n"
        'Return ONLY JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Review this OCR draft for accuracy against the image. If zero errors exist, mark `status` as `\"exact\"`; otherwise mark `\"corrected\"` and fix every discrepancy.\n"
        'Output ONLY valid JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Validate the transcription below using the image. Preserve exact matches and correct any OCR errors minimally.\n"
        'Return strictly JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Examine the image and verify whether the draft transcription is 100% faithful or needs fixes.\n"
        'Reply ONLY with JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Cross-check this proposed transcript with the image. Fix only genuine reading errors; if none exist, return it unchanged with `\"exact\"`.\n"
        'Format strictly as JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Inspect the draft OCR below for subtle character swaps, missing text, or extraneous words relative to the image.\n"
        'Output ONLY valid JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Check whether the candidate OCR below matches the image verbatim; if not, repair all errors cleanly.\n"
        'Return ONLY JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Verify this preliminary OCR output against the image and fix any inaccuracies while leaving correct portions intact.\n"
        'Respond ONLY with valid JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Compare the image with the OCR draft below. Mark `\"exact\"` if identical to the visible text, or `\"corrected\"` with the repaired transcript.\n"
        'Return strictly JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Perform an OCR quality check on the draft below against the image, correcting any misread characters, digits, or lines.\n"
        'Emit ONLY JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Check this OCR transcript carefully against the image: confirm it is exact or output the minimally corrected text.\n"
        'Return ONLY valid JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Determine if the draft transcription below has any OCR defects relative to the image, and fix them if present.\n"
        'Output strictly JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Read the image alongside this draft transcript. Either certify it as `\"exact\"` or supply the corrected version as `\"corrected\"`.\n"
        'Use ONLY JSON format: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Verify every line of the draft below against the image; make minimal edits only where the draft is wrong.\n"
        'Return ONLY JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Evaluate the accuracy of this draft OCR text using the image and repair any discrepancies.\n"
        'Output ONLY valid JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Inspect the candidate text below against the image for OCR errors. Leave exact transcripts unchanged (`\"exact\"`) or fix errors (`\"corrected\"`).\n"
        'Respond strictly with JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    # Eval-only held-out phrasings (3)
    (
        "Reconcile the draft OCR below with the actual image: keep it identical as `\"exact\"` if spotless, or fix every mismatch under `\"corrected\"`.\n"
        'Return ONLY valid JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Check the candidate transcription against the image word by word and either verify it (`\"exact\"`) or emit the minimally repaired text (`\"corrected\"`).\n"
        'Output strictly JSON `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
    (
        "Confirm whether this OCR draft matches the image without error; if any discrepancies exist, return the fixed transcript.\n"
        'Emit ONLY valid JSON: `{{"status": "exact" | "corrected", "corrected_text": "..."}}`.\n\n'
        "DRAFT:\n{draft}"
    ),
]

ORIENTATION_TRAP_DIAGNOSE_PROMPTS = [
    # Train phrasings (21)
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
    (
        "Identify the orientation of this image (`normal`, `rot90`, `rot180`, `rot270`, or `mirror_h`) and transcribe every visible line in reading order.\n"
        'Return ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Determine if this image is upright, rotated clockwise by 90°/180°/270°, or horizontally flipped, and provide a full OCR transcription.\n"
        'Respond strictly with JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Diagnose how this image is oriented (you may call `rotate_view` or `flip_view` to check) and extract all legible text.\n"
        'Emit ONLY JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Classify this image's transform (`normal`, `rot90` = 90° CW, `rot180`, `rot270` = 90° CCW, `mirror_h` = flipped left-right) and read all text.\n"
        'Output ONLY valid JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Inspect the orientation of this image—it could be normal, sideways, upside-down, or mirrored—and transcribe all readable text.\n"
        'Return strictly JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Report both the orientation state of this image and a complete transcription of its visible text.\n"
        'Return ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "First detect whether the image is normal, rotated (90°/180°/270° CW), or mirrored horizontally; then transcribe all visible text in reading order.\n"
        'Format strictly as JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Use `rotate_view` or `flip_view` if helpful to determine whether this image is upright, rotated, or mirrored, and read all visible text.\n"
        'Output ONLY JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Evaluate the geometric orientation of this image and extract its complete text in natural reading order.\n"
        'Respond ONLY with JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Figure out whether this image is upright (`normal`), turned 90°/180°/270° clockwise, or horizontally mirrored (`mirror_h`), and transcribe all text.\n"
        'Return ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Detect any rotation or horizontal reflection applied to this image and read all legible text cleanly.\n"
        'Emit strictly JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Assess how this image is oriented and produce a verbatim OCR transcript of all readable text.\n"
        'Output ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Is this image upright, rotated 90°/180°/270° clockwise, or mirrored left-to-right? Report the orientation and full text.\n"
        'Return ONLY JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Determine the image orientation (`normal`/`rot90`/`rot180`/`rot270`/`mirror_h`) and transcribe every visible word in reading order.\n"
        'Respond strictly with valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Check if this image has been rotated or horizontally mirrored, identify the exact orientation label, and read all visible text.\n"
        'Output ONLY JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Identify whether this image needs rotation or horizontal flipping to read properly, label its current orientation, and transcribe all text.\n"
        'Return ONLY valid JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Analyze the image's orientation (upright, 90°/180°/270° CW, or horizontal mirror) and output all readable text in reading order.\n"
        'Format ONLY as JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Label this image's orientation (`normal`, `rot90`, `rot180`, `rot270`, or `mirror_h`) and extract all visible text accurately.\n"
        'Emit ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Verify the orientation of this image (using visual tools if needed) and provide its complete text transcription.\n"
        'Return strictly JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    # Eval-only held-out phrasings (3)
    (
        "Establish whether this image is upright, rotated clockwise by 90°/180°/270°, or horizontally flipped, and transcribe all legible text.\n"
        'Return ONLY valid JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Inspect this image for rotation or horizontal mirroring, report its orientation class, and read every visible text line in reading order.\n"
        'Output strictly JSON `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
    (
        "Diagnose the orientation (`normal`, `rot90`, `rot180`, `rot270`, `mirror_h`) and transcribe all readable text shown in this image.\n"
        'Emit ONLY JSON: `{{"orientation": "normal" | "rot90" | "rot180" | "rot270" | "mirror_h", "text": "..."}}`.'
    ),
]

ORIENTATION_TRAP_OCR_PROMPTS = [
    # Train phrasings (21)
    "This image may be upside-down, sideways, or mirrored. Use visual tools (`rotate_view`, `flip_view`) if helpful, and transcribe all visible text accurately.",
    "Read all text in this image regardless of its orientation or mirroring (you may rotate or flip the view to inspect it).",
    "Extract every legible text line from this image even if it is rotated or horizontally flipped.",
    "This image might be turned or mirrored; orient it mentally or with visual tools and transcribe all readable text.",
    "Transcribe all visible text in natural reading order, accounting for any rotation or mirroring of the image.",
    "Inspect this possibly rotated or mirrored image and read all visible text faithfully.",
    "Correct for any sideways, inverted, or flipped orientation and output all readable text in this image.",
    "Perform complete OCR on this image—note that it may be rotated or horizontally mirrored.",
    "Whether this image is upright, rotated, or mirrored, transcribe every readable piece of text it contains.",
    "Check the image orientation (use `rotate_view` / `flip_view` if needed) and read all visible text accurately.",
    "Read and transcribe all legible text from this image even if the page is sideways, upside down, or flipped.",
    "Recover all visible text in this image in proper reading order regardless of rotation or reflection.",
    "Transcribe the entire visible text of this image, handling any rotation or horizontal flip.",
    "Output all readable text shown here—be aware the image may be rotated 90°/180°/270° or mirrored.",
    "Examine this image carefully (it could be rotated or mirrored) and transcribe every legible line.",
    "Provide an accurate full transcription of this image despite any rotation or horizontal mirroring.",
    "Rotate or flip the view as needed and transcribe all visible text in this image.",
    "Read every visible word and number in this image, compensating for any rotation or mirroring.",
    "Capture all legible text from this possibly misoriented image in natural reading order.",
    "Perform orientation-robust OCR on this image and output all visible text cleanly.",
    "Transcribe all text present in this image accurately even if it appears upside-down, sideways, or flipped.",
    # Eval-only held-out phrasings (3)
    "Handle any rotation or horizontal mirroring present in this image and transcribe all visible text verbatim.",
    "Read through this potentially rotated or flipped image (using `rotate_view`/`flip_view` if helpful) and output all legible text.",
    "Extract all visible text from this image in natural reading order, compensating for any rotation or reflection.",
]

STRICT_SCHEMA_PROMPTS = [
    # Train phrasings (23)
    "Extract all visible text from this image and return ONLY valid JSON that STRICTLY conforms to the following JSON Schema (no extra keys, exact types, exact bounds):\n```json\n{schema_json}\n```",
    "Perform structured OCR on this image. Your response MUST be valid JSON strictly satisfying this JSON Schema (`additionalProperties: false` is enforced):\n```json\n{schema_json}\n```",
    "Output ONLY a JSON object matching the exact JSON Schema below for all readable text in the image:\n```json\n{schema_json}\n```",
    "Transcribe all legible text in this image into a JSON document that strictly validates against this JSON Schema:\n```json\n{schema_json}\n```",
    "Read the entire image and emit ONLY valid JSON adhering strictly to the schema specified below (no undeclared fields):\n```json\n{schema_json}\n```",
    "Run schema-constrained OCR on this image and return ONLY JSON conforming 100% to the following JSON Schema:\n```json\n{schema_json}\n```",
    "Extract every visible text element and serialize the result as pure JSON matching this exact JSON Schema:\n```json\n{schema_json}\n```",
    "Provide complete OCR for this image formatted strictly according to the JSON Schema below (`additionalProperties: false`):\n```json\n{schema_json}\n```",
    "Return ONLY valid JSON representing all readable text in this image and passing strict validation against:\n```json\n{schema_json}\n```",
    "Capture all legible text in this image as a single JSON payload strictly obeying the schema below:\n```json\n{schema_json}\n```",
    "Convert all visible text in this image into JSON that satisfies every constraint in this JSON Schema:\n```json\n{schema_json}\n```",
    "Produce a schema-valid JSON OCR output covering all readable text in this image using this exact schema:\n```json\n{schema_json}\n```",
    "Transcribe all visible text and format your entire response as valid JSON conforming to the schema below:\n```json\n{schema_json}\n```",
    "Extract all text from this image and emit strictly schema-compliant JSON (exact keys, types, and ranges):\n```json\n{schema_json}\n```",
    "Read all legible text in this image and return ONLY a JSON object valid under this JSON Schema:\n```json\n{schema_json}\n```",
    "Perform complete grounded OCR and output pure JSON strictly governed by the following JSON Schema:\n```json\n{schema_json}\n```",
    "Serialize all visible text in this image into valid JSON matching every rule of the schema below:\n```json\n{schema_json}\n```",
    "Your output must be ONLY valid JSON extracting all text in this image and strictly satisfying:\n```json\n{schema_json}\n```",
    "Recognize all readable text in this image and return ONLY JSON that validates cleanly against this schema:\n```json\n{schema_json}\n```",
    "Extract the full text of this image in strict JSON format conforming to the following schema (no extra properties):\n```json\n{schema_json}\n```",
    "Generate a valid JSON transcription of all visible text in this image matching the exact JSON Schema below:\n```json\n{schema_json}\n```",
    "Read every readable text item in this image and output ONLY JSON obeying all constraints in:\n```json\n{schema_json}\n```",
    "Deliver complete OCR output for this image as pure JSON that strictly satisfies this JSON Schema:\n```json\n{schema_json}\n```",
    # Eval-only held-out phrasings (3)
    "Inspect all readable text in this image and serialize it strictly as valid JSON conforming to the JSON Schema below:\n```json\n{schema_json}\n```",
    "Produce ONLY a JSON object containing all visible text from this image that passes strict validation under:\n```json\n{schema_json}\n```",
    "Transcribe the image's visible text into pure JSON with exact key names, types, and bounds per this schema:\n```json\n{schema_json}\n```",
]

# ---- Format Instructions (varied phrasings with 2 eval-only holdouts per format) ----

FORMAT_PLAIN_TEXT_PROMPTS = [
    # Train (10)
    "Return ONLY the transcribed text in reading order (separate paragraphs with a blank line). No commentary.",
    "Output plain text only in natural reading order, with blank lines between paragraphs and no extra remarks.",
    "Respond strictly with plain text in reading order (use a blank line between paragraphs).",
    "Provide raw plain-text output in reading order; separate distinct paragraphs with an empty line and add no commentary.",
    "Format your answer as plain text only, preserving reading order and separating paragraphs with a blank line.",
    "Emit ONLY the plain transcribed text in natural reading order—no markdown fences, no commentary.",
    "Write only the plain text in reading order, putting a blank line between separate blocks or paragraphs.",
    "Give the result strictly as unadorned plain text in reading order (blank line between paragraphs).",
    "Present the transcription as plain text only in reading order, with zero preamble or explanation.",
    "Output solely the plain text in reading order, separating paragraphs with a single blank line.",
    # Eval-only (2)
    "Use plain text exclusively in natural reading order, separating paragraphs by a blank line with no extra prose.",
    "Deliver ONLY unformatted plain text in reading order (blank line between paragraphs, no commentary).",
]

FORMAT_MARKDOWN_PROMPTS = [
    # Train (10)
    "Return ONLY clean Markdown preserving reading order (use `#` for headings, `-` for lists, fenced code blocks for code, `$$...$$` for formulas). No extra commentary.",
    "Format the output strictly as clean Markdown in reading order (`#` headings, `-` lists, fenced code blocks, `$$...$$` formulas) without commentary.",
    "Respond with clean Markdown only, keeping natural reading order (`#` for headings, `-` for list items, fenced blocks for code, `$$...$$` for math).",
    "Output ONLY Markdown in reading order using `#` for headings, `-` for lists, triple-backtick blocks for code, and `$$...$$` for formulas.",
    "Provide a clean Markdown transcription preserving reading order (`#` headings, `-` bullets, code fences, `$$...$$` formulas) with no extra prose.",
    "Emit strictly Markdown in reading order—use `#` for headings, `-` for lists, fenced code for code blocks, and `$$...$$` for formulas.",
    "Format strictly as Markdown only (`#` headings, `-` list items, fenced code blocks, `$$...$$` formulas), maintaining reading order and omitting commentary.",
    "Return pure Markdown in natural reading order (`#` for headings, `-` for lists, code fences for code, `$$...$$` for formulas).",
    "Write ONLY clean Markdown matching reading order, marking headings with `#`, lists with `-`, code with fences, and formulas with `$$...$$`.",
    "Deliver the transcription solely in clean Markdown (`#` headings, `-` lists, fenced code blocks, `$$...$$` formulas) with zero commentary.",
    # Eval-only (2)
    "Serialize the transcription strictly as clean Markdown in reading order (`#` headings, `-` lists, fenced code, `$$...$$` math) without extra remarks.",
    "Use ONLY clean Markdown preserving natural reading order (`#` headings, `-` list items, fenced code blocks, `$$...$$` formulas).",
]

FORMAT_XML_PROMPTS = [
    # Train (10)
    'Return ONLY valid XML of the form `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Output strictly valid XML matching `<ocr><block type="..."><line>...</line></block></ocr>` with no extra prose.',
    'Format the result solely as valid XML: `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Respond ONLY with well-formed XML structured as `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Emit pure XML of the structure `<ocr><block type="..."><line>...</line></block></ocr>` without commentary.',
    'Provide ONLY valid XML following `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Your entire response must be valid XML in the format `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Return well-formed XML only using `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Encode the transcription strictly as XML: `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Give ONLY valid XML matching the schema `<ocr><block type="..."><line>...</line></block></ocr>`.',
    # Eval-only (2)
    'Serialize the output strictly as well-formed XML: `<ocr><block type="..."><line>...</line></block></ocr>`.',
    'Use ONLY valid XML structured as `<ocr><block type="..."><line>...</line></block></ocr>`, with no surrounding text.',
]

FORMAT_JSON_LINES_PROMPTS = [
    # Train (10)
    'Return ONLY valid JSON: `{{"lines": ["line 1", "line 2", ...]}}` in reading order.',
    'Output strictly valid JSON of the form `{{"lines": ["line 1", "line 2", ...]}}` preserving reading order.',
    'Format your answer as pure JSON: `{{"lines": ["line 1", "line 2", ...]}}` (in reading order, no extra text).',
    'Respond ONLY with JSON `{{"lines": ["line 1", "line 2", ...]}}`, ordered naturally.',
    'Emit valid JSON containing a single `"lines"` array in reading order: `{{"lines": ["line 1", "line 2", ...]}}`.',
    'Provide ONLY valid JSON matching `{{"lines": ["line 1", "line 2", ...]}}` in natural reading order.',
    'Your output must be strictly JSON: `{{"lines": ["line 1", "line 2", ...]}}` ordered from first to last line.',
    'Return pure JSON `{{"lines": ["line 1", "line 2", ...]}}` in reading order with no commentary.',
    'Serialize the lines strictly as JSON: `{{"lines": ["line 1", "line 2", ...]}}` in reading order.',
    'Give ONLY a JSON object `{{"lines": ["line 1", "line 2", ...]}}` listing each line in reading order.',
    # Eval-only (2)
    'Encode all lines in natural reading order as pure JSON: `{{"lines": ["line 1", "line 2", ...]}}`.',
    'Deliver ONLY valid JSON `{{"lines": ["line 1", "line 2", ...]}}` preserving exact reading order.',
]

FORMAT_JSON_BLOCKS_PROMPTS = [
    # Train (10)
    'Return ONLY valid JSON: `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with bbox integers normalized to [0, 1000].',
    'Output strictly valid JSON matching `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` (bbox coordinates in 0..1000 integers).',
    'Format the response solely as JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}`, using 0–1000 normalized integer boxes.',
    'Respond ONLY with valid JSON: `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` where each `bbox` uses [0, 1000] integers.',
    'Emit pure JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with normalized [0, 1000] integer bounding boxes.',
    'Provide ONLY JSON of the form `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` (`bbox` on a 0..1000 integer grid).',
    'Your entire reply must be valid JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with 0–1000 integer boxes.',
    'Return pure JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` (`bbox` integers in [0, 1000], no commentary).',
    'Serialize every block as JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` using [0, 1000] integer coordinates.',
    'Give ONLY valid JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` where `bbox` is normalized to 0..1000 integers.',
    # Eval-only (2)
    'Encode all blocks strictly as valid JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with 0–1000 integer bbox values.',
    'Deliver ONLY JSON `{{"blocks": [{{"type": "...", "text": "...", "bbox": [x0, y0, x1, y1]}}]}}`, normalizing bbox integers to [0, 1000].',
]

FORMAT_JSON_PIXELS_PROMPTS = [
    # Train (10) — Inkling 2 native 1:1 physical-pixel grounded OCR format
    'The image is {w}x{h} pixels. Return ONLY valid JSON: `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` in reading order, where `bbox` uses integer pixel coordinates (x in 0..{w}, y in 0..{h}).',
    'Image dimensions: {w}x{h} px. Output strictly valid JSON matching `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` in reading order with pixel-coordinate boxes (x in [0, {w}], y in [0, {h}]).',
    'Given this {w}x{h} pixel image, format your entire reply as valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with integer pixel bounding boxes (0..{w} horizontally, 0..{h} vertically).',
    'Image size is {w}x{h} pixels. Respond ONLY with pure JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` in natural reading order, using absolute integer pixel coordinates (x in 0..{w}, y in 0..{h}).',
    'For this {w}x{h} image, emit ONLY valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` where each `bbox` is in native pixel coordinates [x0, y0, x1, y1] (x: 0..{w}, y: 0..{h}).',
    'Image resolution: {w}x{h} pixels. Provide ONLY valid JSON of the form `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` in reading order using integer pixel coordinates (0..{w}, 0..{h}).',
    'The input image measures {w}x{h} pixels. Return pure JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with integer pixel bboxes (x in [0, {w}], y in [0, {h}]) and no extra commentary.',
    'This image is {w}x{h} px. Serialize every text line in reading order as valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` with exact pixel coordinates (x in 0..{w}, y in 0..{h}).',
    'Working in native {w}x{h} pixel space, return ONLY valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` in reading order (integer pixel boxes, x in 0..{w}, y in 0..{h}).',
    'Image size: {w}x{h}. Give ONLY valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` ordered by reading sequence, with absolute integer pixel coordinates (x in [0, {w}], y in [0, {h}]).',
    # Eval-only (2)
    'This image has resolution {w}x{h} pixels. Encode all readable text lines strictly as valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` using integer pixel coordinates (x in 0..{w}, y in 0..{h}).',
    'In the native {w}x{h} pixel frame, deliver ONLY valid JSON `{{"items": [{{"text": "...", "bbox": [x0, y0, x1, y1]}}]}}` in reading order with absolute pixel bboxes (x in [0, {w}], y in [0, {h}]).',
]

_CANONICAL_SCHEMA_BODY = (
    '`{{"objects": [{{"type": "paragraph"|"heading"|"list_item"|"table_cell"|"caption"|"sign"|"label"|"code"|"formula"|"kv_pair"|null, '
    '"language": "BCP-47"|null, "script": "ISO-15924"|null, "description": "..."|null, '
    '"colors": ["#RRGGBB"]|null, '
    '"style": {{"font_family": str|null, "font_description": str|null, '
    '"font_weight": "100"|"200"|"300"|"400"|"500"|"600"|"700"|"800"|"900"|null, '
    '"font_style": "normal"|"italic"|"oblique"|null, '
    '"text_case": "lowercase"|"uppercase"|"title"|"sentence"|"mixed"|null, '
    '"text_orientation": "horizontal"|"vertical"|null, '
    '"text_alignment": "left"|"center"|"right"|"justify"|null, '
    '"text_decoration": "none"|"underline"|"line-through"|"overline"|"outline"|"shadow"|null, '
    '"rotation": float(-180..180)|null}}|null, '
    '"lines": [{{"text": "...", "colors": ["#RRGGBB"]|null, '
    '"polygon": [{{"x": float, "y": float}}, ...], "illegible": bool|null}}]}}], "no_text": bool|null}}`'
)

FORMAT_JSON_CANONICAL_PROMPTS = [
    # Train (8)
    (
        "Return ONLY valid JSON conforming to the canonical OCRAnnotation schema: "
        + _CANONICAL_SCHEMA_BODY
        + ' with polygon points in normalized [0.0, 100.0] clockwise order. Use numeric string weights (e.g. "400" for normal, "700" for bold). '
        + "Put `colors` on the parent object if all lines share the same color, otherwise on each line."
    ),
    (
        "Output strictly valid JSON matching the canonical OCRAnnotation format: "
        + _CANONICAL_SCHEMA_BODY
        + ' using clockwise [0.0, 100.0] polygon coordinates, numeric weight strings ("400", "700", ...), and object-level `colors` when uniform across lines.'
    ),
    (
        "Respond ONLY with canonical OCRAnnotation JSON: "
        + _CANONICAL_SCHEMA_BODY
        + ' (clockwise polygons in [0.0, 100.0], string font weights like "400"/"700", shared `colors` on the parent object or per line).'
    ),
    (
        "Serialize the full annotation as pure OCRAnnotation JSON: "
        + _CANONICAL_SCHEMA_BODY
        + ' with polygons normalized to [0.0, 100.0] clockwise. Express `font_weight` as numeric strings ("400" normal, "700" bold) and place uniform `colors` on the parent object.'
    ),
    (
        "Emit ONLY valid OCRAnnotation JSON following: "
        + _CANONICAL_SCHEMA_BODY
        + ' — coordinates in [0.0, 100.0] clockwise order, numeric string weights ("400", "700"), and `colors` on the object if shared across lines else per line.'
    ),
    (
        "Provide strictly canonical OCRAnnotation JSON: "
        + _CANONICAL_SCHEMA_BODY
        + ' with clockwise [0.0, 100.0] polygon vertices, numeric string `font_weight` values, and `colors` placed at object level when identical across lines.'
    ),
    (
        "Your entire output must be valid canonical OCRAnnotation JSON: "
        + _CANONICAL_SCHEMA_BODY
        + ' using [0.0, 100.0] clockwise polygon points, numeric font-weight strings ("400"–"900"), and parent-level `colors` when uniform.'
    ),
    (
        "Format all annotations strictly as canonical OCRAnnotation JSON: "
        + _CANONICAL_SCHEMA_BODY
        + ' (normalized [0.0, 100.0] clockwise polygons; numeric string weights like "400"/"700"; put shared `colors` on the object, differing colors on lines).'
    ),
    # Eval-only (2)
    (
        "Encode the result solely as valid canonical OCRAnnotation JSON: "
        + _CANONICAL_SCHEMA_BODY
        + ' with clockwise [0.0, 100.0] polygon coordinates, numeric string weights ("400" normal, "700" bold), and object-level `colors` when uniform.'
    ),
    (
        "Deliver pure OCRAnnotation JSON conforming to: "
        + _CANONICAL_SCHEMA_BODY
        + ' — polygon points clockwise in [0.0, 100.0], `font_weight` as numeric strings, and `colors` on the parent object if shared else per line.'
    ),
]

FORMAT_DYNAMIC_JSON_WRAPPERS = [
    # Train (8)
    'Return ONLY valid JSON matching: {schema}',
    'Output strictly valid JSON of the form: {schema}',
    'Format your entire reply as valid JSON: {schema}',
    'Respond ONLY with pure JSON matching: {schema}',
    'Emit valid JSON structured as: {schema}',
    'Provide ONLY valid JSON following: {schema}',
    'Serialize the output strictly as JSON: {schema}',
    'Return a single valid JSON object matching: {schema}',
    # Eval-only (2)
    'Encode the result solely as valid JSON: {schema}',
    'Deliver ONLY valid JSON conforming to: {schema}',
]


def _resolve_holdout(n: int, eval_holdout: int | None) -> int:
    if n <= 1:
        return 0
    if eval_holdout is not None:
        return max(1, min(eval_holdout, n - 1))
    if n >= 20:
        return 3
    if n >= 6:
        return 2
    return 1


def select_prompt_pool(
    templates: list[str],
    split: PromptSplit = "train",
    eval_holdout: int | None = None,
) -> list[str]:
    """Return the train, eval-only holdout, or full template pool for a prompt family."""
    if split == "all" or len(templates) <= 1:
        return templates
    k = _resolve_holdout(len(templates), eval_holdout)
    if k <= 0:
        return templates
    return templates[-k:] if split == "eval" else templates[:-k]


def pick_prompt(
    templates: list[str],
    rng: random.Random,
    *,
    split: PromptSplit = "train",
    eval_holdout: int | None = None,
    **kwargs: object,
) -> str:
    """Pick a phrasing from `templates` (honoring train/eval holdout) and ALWAYS apply `.format()`."""
    pool = select_prompt_pool(templates, split=split, eval_holdout=eval_holdout)
    tpl = rng.choice(pool)
    return tpl.format(**kwargs)
