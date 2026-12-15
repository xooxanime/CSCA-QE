"""Verify multilingual tokenizer support for Indic languages."""
import sys
from transformers import AutoTokenizer

MODELS = [
    "xlm-roberta-base",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
]

TEST_SENTENCES = {
    "English": "The economic policy changes were approved by the cabinet yesterday.",
    "Hindi": "मंत्रिमंडल ने कल आर्थिक नीति में बदलाव को मंजूरी दे दी।",
    "Marathi": "मंत्रिमंडळाने काल आर्थिक धोरणातील बदलांना मंजुरी दिली.",
    "Tamil": "பொருளாதாரக் கொள்கை மாற்றங்களுக்கு அமைச்சரவை நேற்று ஒப்புதல் அளித்தது.",
    "Telugu": "ఆర్థిక విధాన మార్పులకు నిన్న మంత్రివర్గం ఆమోదం తెలిపింది.",
    "Gujarati": "કેબિનેટે ગઈકાલે આર્થિક નીતિમાં ફેરફારોને મંજૂરી આપી હતી.",
    "Malayalam": "സാമ്പത്തിക നയ മാറ്റങ്ങൾക്ക് മന്ത്രിസഭ ഇന്നലെ അംഗീകാരം നൽകി."
}

def main():
    for model_name in MODELS:
        print(f"\n=================== Testing {model_name} ===================")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            print(f"Successfully loaded tokenizer for {model_name}. Vocab size: {tokenizer.vocab_size}")
            for lang, text in TEST_SENTENCES.items():
                tokens = tokenizer.tokenize(text)
                ids = tokenizer.encode(text, add_special_tokens=True)
                print(f"[{lang}] Words: {len(text.split())} -> Subwords: {len(tokens)} -> IDs: {len(ids)}")
                print(f"First 5 tokens: {tokens[:5]}")
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")

if __name__ == "__main__":
    main()

