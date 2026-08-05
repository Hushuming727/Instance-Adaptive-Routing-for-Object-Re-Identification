# Data layout

Place original images and source datasets in `raw`, converted training files in `processed`, and RAG entries in `knowledge_base`.

SFT and evaluation files use LLaVA-style records with `image` and `conversations`. GRPO files contain `image`, `problem`, and `solution`. RAG files are a list, or a `data` object, of records containing `image` and `text`. Relative image paths are resolved from the JSON file location.
