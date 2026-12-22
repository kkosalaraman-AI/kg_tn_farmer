from langchain_community.document_loaders import TextLoader

# STEP 1: Load the scheme document
loader = TextLoader(
    "scheme_documents/scheme_8.txt",
    encoding="utf-8"
)

documents = loader.load()

# STEP 2: Convert the document into individual lines
lines = documents[0].page_content.splitlines()

# STEP 3: Define a function to extract a field
def extract_field(field_name):

    for index, line in enumerate(lines):

        if line.strip() == field_name:

            if index + 1 < len(lines):

                value = lines[index + 1].strip()

                if value and not value.endswith(":"):
                    return value

    return "Not specified"


# STEP 4: Extract the structured information
scheme_name = extract_field("Scheme Title/Name:")
department = extract_field("Concerned Department:")
sponsor = extract_field("Sponsered By:")
funding = extract_field("Funding Pattern:")
beneficiaries = extract_field("Beneficiaries:")
benefit = extract_field("Types of Benefits:")

# STEP 5: Display the extracted information
print("\n--- SCHEME DETAILS ---\n")

print("Scheme Name:", scheme_name)
print("Department:", department)
print("Sponsor:", sponsor)
print("Funding Pattern:", funding)
print("Beneficiaries:", beneficiaries)
print("Benefit Type:", benefit)