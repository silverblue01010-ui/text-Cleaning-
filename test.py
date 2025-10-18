from text_cleaner import AdvancedTextCleaner

# Create a cleaner instance
cleaner = AdvancedTextCleaner()

# Test with sample text
sample_text = """
Hey! Check out https://example.com 😀
Email: test@example.com
I can't believe it's working!
<html>Remove this tag</html>
"""

print("=== Original Text ===")
print(sample_text)

print("\n=== Cleaned Text ===")
cleaned = cleaner.clean(sample_text)
print(cleaned)