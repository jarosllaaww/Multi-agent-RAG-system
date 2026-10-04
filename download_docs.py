import os
import requests
from bs4 import BeautifulSoup
import time

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def clean_text(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    main_content = soup.find('article') or soup.find('main') or soup.find('div', class_='body')
    if main_content:
        text = main_content.get_text(separator=' ', strip=True)
        return ' '.join(text.split())
    return ""


def save_text(filename, text):
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  -> Сохранено: {filename} ({len(text)} символов)")


def download_simple(url, filename):
    print(f"Скачиваю: {url}")
    try:
        response = requests.get(url, headers=HEADERS)
        if response.status_code == 200:
            text = clean_text(response.text)
            if text:
                save_text(filename, text)
            else:
                print(f"  -> Не удалось извлечь текст")
        else:
            print(f"  -> Ошибка: {response.status_code}")
    except Exception as e:
        print(f"  -> Ошибка: {e}")
    time.sleep(0.5)


def download_api_modules():
    """Скачивает только основные модули API (верхний уровень)."""
    print("\n=== Скачиваю основные модули API Reference ===")
    start_url = "https://matplotlib.org/stable/api/index.html"

    response = requests.get(start_url, headers=HEADERS)
    if response.status_code != 200:
        print(f"Ошибка загрузки главной страницы: {response.status_code}")
        return

    soup = BeautifulSoup(response.text, 'html.parser')
    all_links = soup.find_all('a', href=True)

    module_links = []
    for link in all_links:
        href = link['href']
        # Берем ссылки, которые заканчиваются на _api.html
        # И НЕ содержат _as_gen/ (это подмодули)
        # И НЕ содержат точек в имени (кроме .html)
        if href.endswith('_api.html') and '_as_gen' not in href and 'prev_api_changes' not in href:
            # Проверяем, что это не вложенный путь
            if '/' not in href:
                full_url = "https://matplotlib.org/stable/api/" + href
                if full_url not in module_links:
                    module_links.append(full_url)

    print(f"Найдено {len(module_links)} основных модулей.")

    save_text("api_index.txt", clean_text(response.text))

    for i, url in enumerate(module_links):
        print(f"[{i + 1}/{len(module_links)}] {url}")
        try:
            r = requests.get(url, headers=HEADERS)
            if r.status_code == 200:
                text = clean_text(r.text)
                if text:
                    name = url.split('/')[-1].replace('.html', '.txt')
                    save_text(f"api_{name}", text)
            time.sleep(0.3)
        except Exception as e:
            print(f"  Ошибка: {e}")


def main():
    print("Начинаю скачивание документов...")

    download_api_modules()

    print("\n=== Скачиваю Release Notes ===")
    download_simple(
        "https://matplotlib.org/stable/release/release_notes.html",
        "release_notes.txt"
    )

    print("\n=== Скачиваю API Changes ===")
    for version in ["3.7.0", "3.8.0", "3.9.0", "3.10.0"]:
        download_simple(
            f"https://matplotlib.org/stable/api/prev_api_changes/api_changes_{version}.html",
            f"api_changes_{version}.txt"
        )

    print("\n=== Скачиваю README ===")
    try:
        r = requests.get("https://raw.githubusercontent.com/matplotlib/matplotlib/main/README.md", headers=HEADERS)
        if r.status_code == 200:
            save_text("readme_github.md", r.text)
    except Exception as e:
        print(f"  Ошибка: {e}")

    print("\n=== Скачиваю Installation ===")
    download_simple(
        "https://matplotlib.org/stable/install/index.html",
        "installation.txt"
    )

    print("\n=== Готово! Все документы скачаны. ===")


if __name__ == "__main__":
    main()