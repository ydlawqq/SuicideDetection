import json
import re
from pathlib import Path


with open(Path(__file__).parent / "emoji_mapping_ru.json", encoding='utf-8') as f:
    emoji_mapping = json.load(f)


def process_emoji(text):
    pattern = r"<emoji>(.*?)</emoji>"

    def replace(match):
        description = match.group(1)
        translated = emoji_mapping.get(description, description)
        return f" <EMOJI>{translated}</EMOJI>"

    return re.sub(pattern, replace, text).strip()
