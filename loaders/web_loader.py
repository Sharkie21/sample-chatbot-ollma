# import requests
# from bs4 import BeautifulSoup

# def load_website(url: str) -> str:
#     html = requests.get(url, timeout=10).text
#     soup = BeautifulSoup(html, "html.parser")
#     return soup.get_text(separator=" ", strip=True)

import requests
from bs4 import BeautifulSoup

def load_website(url):
    r = requests.get(url)
    soup = BeautifulSoup(r.text, "html.parser")
    text = soup.get_text(separator="\n")
    # Wrap in list of dicts
    return [{"page_content": text}]

