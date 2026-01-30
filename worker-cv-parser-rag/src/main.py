import textract
from llama_parse import LlamaParse
#from parsers.pdf_parser import parse_pdf
#from parsers.docx_parser import parse_docx
#from parsers.image_parser import parse_image
from parsers.text_splitter import split_text
from embeddings.bert_embeddings import BertEmbeddings
#from embeddings.roberta_embeddings import RoBERTaEmbeddings
#from embeddings.t5_embeddings import T5Embeddings
#from embeddings.openai_embeddings import OpenAIEmbeddings
#from embeddings.multilingual_e5_embeddings import MultilingualE5Embeddings
#from embeddings.layoutlm_embeddings import LayoutLMEmbeddings
from embeddings.labse_embeddings import LaBSEEmbeddings
from gpt_integration.gpt_query import query_resume_
import os
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain.schema import Document
import re
import time  
import pytesseract  



def clear_doc(doc):
    """
    Cleans a given document string by removing control characters, 
    hexadecimal escape sequences, and leading/trailing whitespace.

    Args:
        doc (str): The input document string to be cleaned.

    Returns:
        str: The cleaned document string.
    """
    cleared_doc = re.sub(r'[\x00-\x1F\x7F-\x9F\n\r\t]', '', doc)  
    cleared_doc = re.sub(r'\\x[0-9A-Fa-f]{2}', '', cleared_doc)
    cleared_doc = re.sub(r'\s+', ' ', cleared_doc)

    return cleared_doc.strip()

def clean_gpt_response(response):
    """
    Cleans the GPT response by removing code block markers and parsing it into a Python object.
    """
    # Remove code block markers (e.g., ```json)
    cleaned_response = re.sub(r"```json|```", "", response).strip()

    # Attempt to parse the cleaned response as JSON
    try:
        return json.loads(cleaned_response)
    except json.JSONDecodeError:
        print(f"Failed to parse JSON: {cleaned_response}")
        return None  # Return None if parsing fails


def select_embedding_model(model_name):
    """
    Selects and initializes the embedding model based on the provided model name.

    Args:
        model_name (str): The name of the embedding model to use.

    Returns:
        An instance of the selected embedding model.
    """
    if model_name == "bert":
        return BertEmbeddings()
    elif model_name == "labse":  # Add support for LaBSE
        return LaBSEEmbeddings()
    else:
        raise ValueError(f"Unsupported embedding model: {model_name}")

def correct_text_with_gpt(text):
    """
    Uses GPT to correct spelling and word errors in the given text.
    """
    import openai
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not found in environment. Skipping correction.")
        return text
    openai.api_key = api_key
    prompt = (
        "Correct all spelling and word errors in the following resume text. "
        "Do not change the meaning or formatting. DO Not change the language of the original text. Only fix typos and incorrect words:\n\n"
        f"{text}"
    )
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            temperature=0.01,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that corrects spelling and word errors in resumes."},
                {"role": "user", "content": prompt}
            ],
        )
        corrected = response.choices[0].message.content.strip()
        return corrected
    except Exception as e:
        print(f"Error during GPT correction: {e}")
        return text

def parse_cv(file_path):
    try:
        raw_text = textract.process(file_path).decode("utf-8")
        raw_text = clear_doc(raw_text) 
        print ("parsing with textract")
        if not raw_text: 
            print("Falling back to LlamaParse...")
            parser = LlamaParse(
                api_key=os.getenv("LLMA_CLOUD_API_KEY"),
                result_type="text",
                content_guideline_instruction=(
                    "This is a resume, gather related facts together and format it as bullet points with headers"
                )
            )
            lama_doc = parser.load_data(file_path)
            raw_text = lama_doc[0].text
            raw_text = clear_doc(raw_text) 
            # --- GPT ile harf ve kelime hatalarını düzelt ---
        raw_text = correct_text_with_gpt(raw_text)
        print(raw_text)

        return raw_text
    except Exception as e:
        raise ValueError(f"Error parsing CV: {e}")



def calculate_cv_fill_rate(cv_dict) -> float:
    """
    Calculates the fill rate of a CV represented as a nested dict (parsed from JSON).
    Returns a float between 0.0 and 1.0.
    """
    exclude_fields = {
        "cover_letter", "awards", "hobbies", "fill_rate",
        "urls", "date_of_birth", "address", "has_driving_license", "military_service", "projects"
    }
    def count_filled_and_total(obj, path=None):
        if path is None:
            path = []
        filled = 0
        total = 0
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in exclude_fields:
                    continue
                total += 1
                if isinstance(v, dict):
                    f, t = count_filled_and_total(v, path + [k])
                    filled += f
                    total += t - 1
                elif isinstance(v, list):
                    if v and all(isinstance(item, dict) for item in v):
                        for item in v:
                            f, t = count_filled_and_total(item, path + [k])
                            filled += f
                            total += t
                    elif v:
                        filled += 1
                elif v not in (None, "", [], {}):
                    filled += 1
        else:
            if obj not in (None, "", [], {}):
                filled += 1
                total += 1
        return filled, total
    filled, total = count_filled_and_total(cv_dict)
    return filled / total if total > 0 else 0.0

def main():
    # Suppress Hugging Face tokenizers parallelism warning
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    start_time = time.time()  # Start timing
    print(f"cv reading")  # Debugging line




    #FILE PATH BURADAAAAAAAAAAAAAAAAAAAA
    cv_file_path = 'src/data/Ezgi_Yagcilar_CV_Guncel.pdf'
    print(f"cv parsing")  # Debugging line
    cv_text = parse_cv(cv_file_path) 
    print(f"cv parsed")  # Debugging line

    document = Document(page_content=cv_text, metadata={"name": "CV Document"})
    text_chunks = split_text([document])
    chunk_texts = [chunk.page_content for chunk in text_chunks]
    print(f"Number of chunks: {len(chunk_texts)}")  # Debugging line
    embedding_model_name = "bert"  # Change this to "labse" for LaBSE embeddings
    print(f"Selected embedding model: {embedding_model_name}")  # Debugging line
    embedding_model = select_embedding_model(embedding_model_name)
    chunk_embeddings = embedding_model.generate_embeddings(chunk_texts)
    
    api_key = os.getenv("OPENAI_API_KEY")
    gpt_query = query_resume_(api_key)
    print(gpt_query, "GPT query initialized.")

    query_methods = [
        "ask_basics",
        "ask_coverletter",
        "ask_education",
        "ask_work_experience",
        "ask_skills",
        "ask_certifications",
        "ask_languages",
        "ask_hobbies",
        "ask_awards",
        "ask_references",
        "ask_projects"
    ]

    final_result = {
        "profile": {
            "basics": {},
            "cover_letter": "",
            "educations": [],
            "professional_experiences": [],
            "skills": [],
            "trainings_and_certifications": [],
            "languages": [],
            "hobbies": [],
            "awards": [],
            "references": [],
            "projects": []
        }
    }

    for method_name in query_methods:
        try:
            query_function = getattr(gpt_query, method_name)
            query_text, schema = query_function(cv_text)

            query_embedding = embedding_model.generate_embeddings([query_text])[0]
            similarities = cosine_similarity([query_embedding], chunk_embeddings)[0]
            top_indices = np.argsort(similarities)[::-1][:4]
            relevant_chunks = [chunk_texts[i] for i in top_indices]

            context = " ".join(relevant_chunks)
            full_query = f"{query_text}\n\n{context}"
            result = gpt_query.query_resume(full_query, schema)

            parsed_result = clean_gpt_response(result)
            if parsed_result is None:
                print(f"Failed to parse result for {method_name}.")
                continue
            # Update the final_result dynamically based on the method_name
            if method_name == "ask_basics":
                final_result["profile"]["basics"] = parsed_result
            elif method_name == "ask_coverletter":
                final_result["profile"]["cover_letter"] = parsed_result
            elif method_name == "ask_education":
                final_result["profile"]["educations"] = parsed_result
            elif method_name == "ask_work_experience":
                final_result["profile"]["professional_experiences"] = parsed_result
            elif method_name == "ask_skills":
                final_result["profile"]["skills"] = parsed_result
            elif method_name == "ask_certifications":
                final_result["profile"]["trainings_and_certifications"] = parsed_result
            elif method_name == "ask_languages":
                final_result["profile"]["languages"] = parsed_result
            elif method_name == "ask_hobbies":
                final_result["profile"]["hobbies"] = parsed_result
            elif method_name == "ask_awards":
                final_result["profile"]["awards"] = parsed_result
            elif method_name == "ask_references":
                final_result["profile"]["references"] = parsed_result
            elif method_name == "ask_projects":
                final_result["profile"]["projects"] = parsed_result

        except Exception as e:
            print(f"Error processing {method_name}: {e}")

    # Print the final structured JSON only once at the end
    print("\nFinal Structured JSON:")
    print(json.dumps(final_result, ensure_ascii=False, indent=2))

    fill_rate = calculate_cv_fill_rate(final_result)
    print(f"\nCV Fill Rate: {fill_rate:.2%}")

    end_time = time.time()  # End timing
    print(f"\nTime consumed: {end_time - start_time:.2f} seconds")  # Print time consumed

if __name__ == "__main__":
    main()
