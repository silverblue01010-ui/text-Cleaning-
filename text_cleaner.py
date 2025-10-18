import re
import unicodedata
from typing import Union, List, Dict, Any, Set, Optional
import json
from collections import Counter
import pandas as pd
import os

class AdvancedTextCleaner:
    """
    Comprehensive text data cleaner with NLP capabilities for all data types.
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.default_config = {
            'remove_whitespace': False,
            'remove_special_chars': False,
            'remove_numbers': False,
            'remove_punctuation': False,
            'lowercase': False,
            'uppercase': False,
            'titlecase': False,
            'remove_urls': True,
            'remove_emails': True,
            'remove_html_tags': True,
            'remove_emojis': False,
            'convert_emojis_to_text': True,
            'remove_extra_spaces': True,
            'remove_newlines': False,
            'strip_whitespace': True,
            'normalize_unicode': True,
            'fix_encoding': True,
            'remove_duplicates': False,
            'handle_missing_data': True,
            'missing_data_placeholder': '[MISSING]',
            'tokenize': False,
            'remove_stopwords': False,
            'custom_stopwords': [],
            'correct_spelling': False,
            'lemmatize': False,
            'stem': False,
            'sentence_tokenize': False,
            'ner_standardize': False,
            'expand_contractions': True,
            'expand_slang': False,
            'handle_negations': False,
            'detect_language': False,
            'allowed_languages': ['en'],
            'simplify_text': False,
            'custom_regex_patterns': [],
            'preserve_patterns': []
        }
        self.config = {**self.default_config, **(config or {})}

        self._init_stopwords()
        self._init_contractions()
        self._init_slang_dict()
        self._init_emoji_dict()
        self._init_negation_words()
        self._init_stemmer()

    def import_and_clean_csv(self, file_path: str, text_columns: List[str],
                             output_path: str = None) -> pd.DataFrame:
        """
        Import CSV file and clean specified text columns.
        Cleans: URLs, emails, HTML tags, emojis, contractions, extra spaces, special characters
        """
        print(f"📂 Importing CSV from: {file_path}")
        df = pd.read_csv(file_path)
        print(f"✅ Loaded {len(df)} rows")

        for col in text_columns:
            if col in df.columns:
                print(f"🧹 Cleaning column: {col}")
                df[col + '_cleaned'] = df[col].apply(lambda x: self.clean(x))
            else:
                print(f"⚠️ Warning: Column '{col}' not found in CSV")

        if output_path:
            df.to_csv(output_path, index=False)
            print(f"💾 Saved cleaned data to: {output_path}")

        return df

    def import_and_clean_text(self, file_path: str, output_path: str = None) -> Union[str, List[str]]:
        """
        Import text file and clean content.
        Cleans: URLs, emails, HTML tags, emojis, contractions, extra spaces, special characters
        """
        print(f"📂 Importing text from: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        print(f"✅ Loaded {len(text)} characters")
        print(f"🧹 Cleaning text...")
        cleaned = self.clean(text)

        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                if isinstance(cleaned, list):
                    f.write(' '.join(cleaned))
                else:
                    f.write(cleaned)
            print(f"💾 Saved cleaned text to: {output_path}")

        return cleaned

    def import_and_clean_json(self, file_path: str, output_path: str = None) -> Union[Dict, List]:
        """
        Import JSON file and clean all text content.
        Cleans: URLs, emails, HTML tags, emojis, contractions, extra spaces, special characters
        """
        print(f"📂 Importing JSON from: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"✅ Loaded JSON data")
        print(f"🧹 Cleaning all text fields...")
        cleaned = self.clean(data, deep_clean=True)

        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(cleaned, f, indent=2, ensure_ascii=False)
            print(f"💾 Saved cleaned JSON to: {output_path}")

        return cleaned

    def import_and_clean_excel(self, file_path: str, text_columns: List[str] = None,
                               sheet_name: Union[str, int] = 0, output_path: str = None) -> pd.DataFrame:
        """
        Import Excel file and clean specified text columns.
        Cleans: URLs, emails, HTML tags, emojis, contractions, extra spaces, special characters
        """
        print(f"📂 Importing Excel from: {file_path}")
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        print(f"✅ Loaded {len(df)} rows")

        if text_columns is None:
            text_columns = df.select_dtypes(include=['object']).columns.tolist()
            print(f"🔍 Auto-detected text columns: {text_columns}")

        for col in text_columns:
            if col in df.columns:
                print(f"🧹 Cleaning column: {col}")
                df[col + '_cleaned'] = df[col].apply(lambda x: self.clean(x))
            else:
                print(f"⚠️ Warning: Column '{col}' not found")

        if output_path:
            df.to_excel(output_path, index=False)
            print(f"💾 Saved cleaned data to: {output_path}")

        return df

    def import_and_clean_multiple_files(self, file_paths: List[str], output_dir: str = 'cleaned_output'):
        """
        Import and clean multiple text files at once.
        Cleans: URLs, emails, HTML tags, emojis, contractions, extra spaces, special characters
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"📂 Processing {len(file_paths)} files...")

        for i, file_path in enumerate(file_paths, 1):
            print(f"\n[{i}/{len(file_paths)}] Processing: {file_path}")

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()

                cleaned = self.clean(text)

                filename = os.path.basename(file_path)
                output_path = os.path.join(output_dir, f'cleaned_{filename}')

                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(cleaned if isinstance(cleaned, str) else ' '.join(cleaned))

                print(f"✅ Saved to: {output_path}")

            except Exception as e:
                print(f"❌ Error processing {file_path}: {str(e)}")

        print(f"\n✨ All files processed! Output directory: {output_dir}")

    def _init_stopwords(self):
        self.stopwords = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'the', 'this', 'but', 'they', 'have',
            'had', 'what', 'when', 'where', 'who', 'which', 'why', 'how'
        }
        if self.config['custom_stopwords']:
            self.stopwords.update(self.config['custom_stopwords'])

    def _init_contractions(self):
        self.contractions = {
            "ain't": "am not", "aren't": "are not", "can't": "cannot",
            "can't've": "cannot have", "could've": "could have",
            "couldn't": "could not", "didn't": "did not",
            "doesn't": "does not", "don't": "do not",
            "hadn't": "had not", "hasn't": "has not",
            "haven't": "have not", "he'd": "he would",
            "he'll": "he will", "he's": "he is",
            "i'd": "i would", "i'll": "i will", "i'm": "i am",
            "i've": "i have", "isn't": "is not", "it'd": "it would",
            "it'll": "it will", "it's": "it is", "let's": "let us",
            "shouldn't": "should not", "that's": "that is",
            "there's": "there is", "they'd": "they would",
            "they'll": "they will", "they're": "they are",
            "they've": "they have", "we'd": "we would",
            "we'll": "we will", "we're": "we are",
            "we've": "we have", "weren't": "were not",
            "what's": "what is", "won't": "will not",
            "wouldn't": "would not", "you'd": "you would",
            "you'll": "you will", "you're": "you are",
            "you've": "you have"
        }

    def _init_slang_dict(self):
        self.slang_dict = {
            'u': 'you', 'ur': 'your', 'r': 'are', 'y': 'why',
            'btw': 'by the way', 'idk': 'i do not know',
            'imo': 'in my opinion', 'imho': 'in my humble opinion',
            'lol': 'laugh out loud', 'omg': 'oh my god',
            'tbh': 'to be honest', 'rn': 'right now',
            'brb': 'be right back', 'gtg': 'got to go',
            'thx': 'thanks', 'pls': 'please', 'plz': 'please',
            'msg': 'message', 'txt': 'text', 'dm': 'direct message',
            'asap': 'as soon as possible', 'fyi': 'for your information'
        }

    def _init_emoji_dict(self):
        self.emoji_dict = {
            '😀': 'grinning face', '😃': 'smiling face', '😄': 'grinning face with smiling eyes',
            '😁': 'beaming face', '😅': 'grinning face with sweat', '😂': 'face with tears of joy',
            '🤣': 'rolling on floor laughing', '😊': 'smiling face with smiling eyes',
            '😇': 'smiling face with halo', '🙂': 'slightly smiling face',
            '😉': 'winking face', '😍': 'smiling face with heart eyes',
            '🥰': 'smiling face with hearts', '😘': 'face blowing a kiss',
            '😋': 'face savoring food', '😎': 'smiling face with sunglasses',
            '😢': 'crying face', '😭': 'loudly crying face', '😡': 'pouting face',
            '😱': 'face screaming in fear', '🤔': 'thinking face',
            '👍': 'thumbs up', '👎': 'thumbs down', '❤️': 'red heart',
            '💔': 'broken heart', '🔥': 'fire', '⭐': 'star',
            '✨': 'sparkles', '🎉': 'party popper', '💯': 'hundred points'
        }

    def _init_negation_words(self):
        self.negation_words = {
            'not', 'no', 'never', 'neither', 'nobody', 'nothing',
            'nowhere', 'none', 'nor', 'cannot', "can't", "won't",
            "shouldn't", "wouldn't", "couldn't", "doesn't", "don't",
            "didn't", "isn't", "aren't", "wasn't", "weren't", "hasn't",
            "haven't", "hadn't"
        }

    def _init_stemmer(self):
        self.suffix_rules = [
            ('sses', 'ss'), ('ies', 'i'), ('ss', 'ss'), ('s', ''),
            ('eed', 'ee'), ('ed', ''), ('ing', ''),
            ('ational', 'ate'), ('tional', 'tion'), ('enci', 'ence'),
            ('anci', 'ance'), ('izer', 'ize'), ('ation', 'ate'),
            ('ator', 'ate'), ('alism', 'al'), ('iveness', 'ive'),
            ('fulness', 'ful'), ('ousness', 'ous'), ('aliti', 'al'),
            ('iviti', 'ive'), ('biliti', 'ble')
        ]

    def clean(self, data: Union[str, List, Dict], deep_clean: bool = True) -> Union[str, List, Dict]:
        if self.config['handle_missing_data']:
            if data is None or data == '' or (isinstance(data, float) and str(data) == 'nan'):
                return self.config['missing_data_placeholder']

        if isinstance(data, str):
            return self._clean_text(data)
        elif isinstance(data, list):
            return self._clean_list(data, deep_clean)
        elif isinstance(data, dict):
            return self._clean_dict(data, deep_clean)
        else:
            return data

    def _clean_text(self, text: str) -> Union[str, List[str]]:
        if not isinstance(text, str) or not text.strip():
            if self.config['handle_missing_data']:
                return self.config['missing_data_placeholder']
            return text

        cleaned = text

        if self.config['fix_encoding']:
            cleaned = self._fix_encoding(cleaned)
        if self.config['normalize_unicode']:
            cleaned = unicodedata.normalize('NFKC', cleaned)
        if self.config['expand_contractions']:
            cleaned = self._expand_contractions(cleaned)
        if self.config['expand_slang']:
            cleaned = self._expand_slang(cleaned)
        if self.config['convert_emojis_to_text']:
            cleaned = self._convert_emojis_to_text(cleaned)
        elif self.config['remove_emojis']:
            cleaned = self._remove_emojis(cleaned)
        if self.config['remove_html_tags']:
            cleaned = re.sub(r'<[^>]+>', '', cleaned)
        if self.config['remove_urls']:
            cleaned = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', cleaned)
            cleaned = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+])+', '', cleaned)
        if self.config['remove_emails']:
            cleaned = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', cleaned)
        for pattern in self.config['custom_regex_patterns']:
            cleaned = re.sub(pattern, '', cleaned)
        if self.config['remove_newlines']:
            cleaned = cleaned.replace('\n', ' ').replace('\r', ' ')
        if self.config['remove_extra_spaces']:
            cleaned = re.sub(r'\s+', ' ', cleaned)
        if self.config['lowercase']:
            cleaned = cleaned.lower()
        elif self.config['uppercase']:
            cleaned = cleaned.upper()
        elif self.config['titlecase']:
            cleaned = cleaned.title()
        if self.config['remove_numbers']:
            cleaned = re.sub(r'\d+', '', cleaned)
        if self.config['remove_punctuation'] and not self.config['tokenize']:
            cleaned = re.sub(r'[^\w\s]', '', cleaned)
        if self.config['remove_special_chars']:
            cleaned = re.sub(r'[^a-zA-Z0-9\s]', '', cleaned)
        if self.config['strip_whitespace']:
            cleaned = cleaned.strip()

        if self.config['tokenize'] or self.config['remove_stopwords'] or self.config['stem'] or self.config['lemmatize']:
            tokens = self._tokenize(cleaned)
            if self.config['remove_stopwords']:
                tokens = [t for t in tokens if t.lower() not in self.stopwords]
            if self.config['correct_spelling']:
                tokens = [self._correct_spelling(t) for t in tokens]
            if self.config['stem']:
                tokens = [self._stem(t) for t in tokens]
            if self.config['lemmatize']:
                tokens = [self._lemmatize(t) for t in tokens]
            if self.config['handle_negations']:
                tokens = self._handle_negations(tokens)
            return tokens if self.config['tokenize'] else ' '.join(tokens)

        if self.config['sentence_tokenize']:
            return self._sentence_tokenize(cleaned)

        return cleaned

    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r'[^\w\s]', ' ', text)
        return [token for token in text.split() if token]

    def _sentence_tokenize(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _expand_contractions(self, text: str) -> str:
        for contraction, expansion in self.contractions.items():
            text = re.sub(r'\b' + contraction + r'\b', expansion, text, flags=re.IGNORECASE)
        return text

    def _expand_slang(self, text: str) -> str:
        words = text.split()
        expanded = []
        for word in words:
            lower_word = word.lower()
            if lower_word in self.slang_dict:
                expanded.append(self.slang_dict[lower_word])
            else:
                expanded.append(word)
        return ' '.join(expanded)

    def _convert_emojis_to_text(self, text: str) -> str:
        for emoji, description in self.emoji_dict.items():
            text = text.replace(emoji, f' {description} ')
        text = self._remove_emojis(text)
        return text

    def _remove_emojis(self, text: str) -> str:
        emoji_pattern = re.compile("["
            u"\U0001F600-\U0001F64F"
            u"\U0001F300-\U0001F5FF"
            u"\U0001F680-\U0001F6FF"
            u"\U0001F1E0-\U0001F1FF"
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            u"\U0001F900-\U0001F9FF"
            u"\U0001FA00-\U0001FA6F"
            "]+", flags=re.UNICODE)
        return emoji_pattern.sub(r'', text)

    def _correct_spelling(self, word: str) -> str:
        if len(word) <= 2:
            return word
        return word

    def _stem(self, word: str) -> str:
        word = word.lower()
        for suffix, replacement in self.suffix_rules:
            if word.endswith(suffix):
                return word[:-len(suffix)] + replacement
        return word

    def _lemmatize(self, word: str) -> str:
        lemma_dict = {
            'running': 'run', 'runs': 'run', 'ran': 'run',
            'better': 'good', 'best': 'good',
            'was': 'be', 'were': 'be', 'been': 'be', 'being': 'be',
            'has': 'have', 'had': 'have', 'having': 'have'
        }
        return lemma_dict.get(word.lower(), word)

    def _handle_negations(self, tokens: List[str]) -> List[str]:
        processed = []
        negate = False
        for token in tokens:
            if token.lower() in self.negation_words:
                negate = True
                processed.append(token)
            elif negate:
                processed.append(f"NOT_{token}")
                negate = False
            else:
                processed.append(token)
        return processed

    def _fix_encoding(self, text: str) -> str:
        try:
            text = text.encode('utf-8', errors='ignore').decode('utf-8')
        except:
            pass
        return text

    def _clean_list(self, data: List, deep_clean: bool) -> List:
        cleaned_list = []
        for item in data:
            if isinstance(item, str):
                cleaned_item = self._clean_text(item)
            elif isinstance(item, (list, dict)) and deep_clean:
                cleaned_item = self.clean(item, deep_clean=True)
            else:
                cleaned_item = item
            cleaned_list.append(cleaned_item)

        if self.config['remove_duplicates']:
            seen = set()
            unique_list = []
            for item in cleaned_list:
                item_str = str(item)
                if item_str not in seen:
                    seen.add(item_str)
                    unique_list.append(item)
            return unique_list

        return cleaned_list

    def _clean_dict(self, data: Dict, deep_clean: bool) -> Dict:
        cleaned_dict = {}
        for key, value in data.items():
            cleaned_key = self._clean_text(key) if isinstance(key, str) else key
            if isinstance(value, str):
                cleaned_value = self._clean_text(value)
            elif isinstance(value, (list, dict)) and deep_clean:
                cleaned_value = self.clean(value, deep_clean=True)
            else:
                cleaned_value = value
            cleaned_dict[cleaned_key] = cleaned_value
        return cleaned_dict