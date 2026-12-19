"""Base interface for translation engines.

Implemented by ``SanskritToEnglishTranslator`` in ``src/translate.py``.
"""

from abc import ABC, abstractmethod
from typing import List, Union


class TranslationModel(ABC):
    """Common interface every translation engine in this project follows."""

    @abstractmethod
    def translate(self, text: Union[str, List[str]]) -> Union[str, List[str]]:
        """Translate a single string, or a list of strings, to English."""
        raise NotImplementedError
