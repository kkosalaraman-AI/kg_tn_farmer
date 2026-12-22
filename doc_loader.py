import os
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from langchain_community.document_loaders import WebBaseLoader

# STEP 1: Government scheme listing page

url = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="

# STEP 2: Retrieve the webpage

response = requests.get(url, timeout=30)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

# STEP 3: Extract all individual scheme links

scheme_links = []

for link in soup.find_all("a", href=True):

    href = link["href"]

    if "scheme_details.php" in href.lower():

        full_url = urljoin(response.url, href)

        if full_url not in scheme_links:

            scheme_links.append(full_url)

            scheme_name = link.get_text(strip=True)

            print(f"{len(scheme_links)}. {scheme_name}")
            print(full_url)

print("\nTotal schemes found:", len(scheme_links))

# STEP 4: Create a folder to store scheme documents

os.makedirs("scheme_documents", exist_ok=True)

documents = []
failed_links = []

print("\nLoading individual scheme details...\n")

# STEP 5: Load each scheme using LangChain WebBaseLoader

for index, scheme_url in enumerate(scheme_links, start=1):

    try:

        loader = WebBaseLoader(
            scheme_url,
            requests_kwargs={"timeout": 30},
            raise_for_status=True,
            bs_get_text_kwargs={
                "separator": "\n",
                "strip": True
            }
        )

        document = loader.load()[0]

        # Validate the extracted content
        if "scheme title/name" not in document.page_content.lower():
            raise ValueError("Scheme details not found")

        # STEP 6: Save each scheme as a text file

        file_name = f"scheme_documents/scheme_{index}.txt"

        with open(file_name, "w", encoding="utf-8") as file:

            file.write(f"Source URL: {scheme_url}\n\n")
            file.write(document.page_content)

        documents.append(document)

        print(f"Scheme {index} loaded successfully!")

    except Exception as error:

        failed_links.append(scheme_url)

        print(f"Scheme {index} failed: {error}")

    time.sleep(1)

# STEP 7: Display final results

print("\n--- EXTRACTION SUMMARY ---")

print("Total schemes found:", len(scheme_links))
print("Successfully loaded:", len(documents))
print("Failed to load:", len(failed_links))

if failed_links:

    print("\nFailed scheme URLs:")

    for failed_url in failed_links:
        print(failed_url)

if len(documents) == 53:

    print("\nAll 53 schemes extracted successfully!")

else:

    print("\nSome schemes are missing. Please verify.")