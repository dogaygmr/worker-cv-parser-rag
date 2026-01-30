from dotenv import load_dotenv
import openai
from langdetect import detect
from datetime import datetime, timezone


load_dotenv()

# --- SCHEMA SNIPPETS FOR LLM OUTPUT ---
BASICS_SCHEMA = '''{
  "first_name": null,
  "middle_name": null,
  "last_name": null,
  "gender": null,
  "emails": [null],
  "urls": [null],
  "phone_numbers": [null],
  "date_of_birth": {"year": null, "month": null, "day": null},
  "address": {
    "country": null,
    "city": null,
    "district": null,
    "neighborhood": null
  },
  "title": null,
  "has_driving_license": null,
  "military_service": null,
  "last_work_position": null
  }'''

COVER_LETTER_SCHEMA = '""'

EDUCATION_SCHEMA = '''[
  {
    "issuing_organization": null,
    "location": {
        "country": null,
        "city": null
    },
    "degree": null,
    "department_name": null,
    "faculty_name": null,
    "start_date": null,
    "is_current": null,
    "end_date": null,
    "gpa": null
  }
]'''

WORK_EXPERIENCE_SCHEMA = '''[
  {
    "company_name": null,
    "location": {
        "country": null,
        "city": null
    },
    "position": null,
    "is_intern": null,
    "start_date": {"year": null, "month": null},
    "is_current": null,
    "end_date": {"year": null, "month": null},
    "description": null
  }
]'''

SKILL_SCHEMA = '''[
  {
    "name": null,
    "level": null  }
]'''

CERTIFICATION_SCHEMA = '''[
  {
    "year": null,
    "issuing_organization": null,
    "description": null,
    "type": null  }
]'''

LANGUAGE_SCHEMA = '''[
  {
    "name": null,
    "iso_code": null,
    "fluency": null  }
]'''

HOBBY_SCHEMA = '''[null]'''


AWARD_SCHEMA = '''[
  {
    "name": null,
    "description": null,
    "year": null,
    "type": null }
]'''

REFERENCE_SCHEMA = '''[
  {
    "reference_name": null,
    "reference_phone_number": null,
    "reference_email": null,
    "reference_company": null,
    "reference_position": null,
    "reference_description": null,
    "reference_type": null
  }
]'''

PROJECT_SCHEMA = '''[
  {
    "name": null,
    "description": null,
    "start_date": {"year": null, "month": null},
    "end_date": {"year": null, "month": null},
    "is_current": null,
    "role": null,
    "technologies": [null],
    "url": null
  }
]'''


class query_resume_:
    def __init__(self, api_key):
        openai.api_key = api_key

    def query_resume(self, query, schema=None):
        system_message = f"""
        Bugün {datetime.now(timezone.utc)} UTC.
        You are a cv parse expert.
        Parse the provided CV text and extract the information based on the query.
        The CV text is provided in the query.
        Do not generate any additional text or explanations.
        The output should be in the same language as the CV text.
        The output should be a valid JSON object with the relevant information.
        {f'The output MUST match this schema: {schema}' if schema else ''}
        """

        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            temperature=0.01,
            max_tokens=5000,
            messages=[
                {
                    "role": "system",
                    "content": system_message,
                },
                {"role": "user", "content": query},
            ],
        )
        return response.choices[0].message.content

    def ask_basics(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = """Kişisel bilgileri bir liste halinde çıkar: first_name, middle_name, last_name, gender, emails (cv sahibinin), urls, phone_numbers (cv sahibinin), date_of_birth, address, title, has_driving_license, military_service, last_work_position (tarihi en geç yıla sahip olan deneyime ait pozisyon)."""
        else:
            query = """Based on the following CV text, extract personal information correctly as a JSON object with the following fields: first_name, middle_name, last_name, gender, emails (of cv owner in format '...@....com'), urls, phone_numbers (of cv owner), date_of_birth, address, title, has_driving_license, military_service, last_work_position (Position of experience with the latest year). Don't change anything take them as they are."""
        return query, BASICS_SCHEMA

    def ask_coverletter(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = """CV'deki özgeçmiş mektubu (cover letter) bölümünü olduğu gibi çıkar. Eğer böyle bir bölüm yoksa hiçbir şey üretme. Adayın hayatını, heyecanını ve niteliklerini 'BEN, BENİM, KENDİME AİT' sözcükleriyle anlatan bir metin varsa coverletter olarak çıkar."""
        else:
            query = """Extract the whole cover letter section from the CV, which describes the candidate's enthusiasm and qualifications with'I , MY , OWN' words. IF there is no cover letter section, DO NOT PRODUCE ANYTHING."""
        return query, COVER_LETTER_SCHEMA

    def ask_education(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = """Eğitim ve öğrenim geçmişini bir liste halinde çıkar: bağlı olduğu üniversite ya da lise ismi, lokasyon, derece, departman, fakülte, başlama tarihi, devam etme durumu, bitiş tarihi, gpa."""
        else:
            query = """Based on the following CV text, extract education history as a list of objects with: university or high school as issuing_organisation, location, degree, department_name, faculty_name, start_date, is_current, end_date, gpa."""
        return query, EDUCATION_SCHEMA

    def ask_work_experience(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = """CV'deki profesyonel deneyim bilgilerini bir liste halinde çıkar. Her deneyimi ayrı bir nesne olarak ele al ve şu alanları içermesini sağla: şirket adı, pozisyon, intern olma bilgisi,  başlama tarihi, devam etme bilgisi, bitiş tarihi ve sorumlulukların açıklaması. Tüm deneyimleri eksiksiz bir şekilde çıkar ve birbirine karıştırmadan olduğu gibi al. Diğer bölümlerden bilgi çekme."""
        else:
            query = """Extract all professional experiences from the CV text as a list of objects. Treat each experience as a separate object and include the following fields: company_name, position, is_intern, start_date, is_current, end_date, and description of responsibilities. Ensure all experiences are extracted completely and do not mix descriptions from different experiences. Do not pull information from other sections. Don't add any additional information to description."""
        return query, WORK_EXPERIENCE_SCHEMA

    def ask_skills(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Yetenekleri belirten bölüm altında yer alan yetenekleri ve uzmanlıkları bir liste halinde çıkar: isim, seviye. Eğer bilgiler eksikse null olarak döndür. Eğer Yetenekler, kendine özel bir bölüm altında tek tek yazılmadıysa, yetenek çıkarma. Başka alanlardan yetenek bilgisi çekme. Örnek:\n            [\n                {\n                \"name\": \"Python\",\n                \"level\": \"Orta\"\n                },\n                {\n                \"name\": \"Docker\",\n                \"level\": \"null\"\n                } \n            ]"""
            )
        else:
            query = ("""Based on the following CV text, don't extract skills from another parts of the CV. Extract all listed skills and expertizes from corresponding section as a list of objects. Extract technical skills and Personal Development Skills or Soft skills. If some informations are missing return them as null. If skills are not listed under a separate section, do not extract skills. Do not extract skill information from other sections, return skill section as null. Example:\n            [\n                {\n                \"name\": \"Python\",\n                \"level\": \"Intermediate\"\n                },\n                {\n                \"name\": \"Docker\",\n                \"level\": \"Advanced\"\n                } \n            ]"""
            )
        return query, SKILL_SCHEMA

    def ask_certifications(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Sertifikaları ve kursları bir liste halinde çıkar: yıl, veren kuruluş, açıklama ve tür. Eğer bilgiler eksikse null olarak döndür. Örneği çıktıda yazma. Eğitim-öğretim bilgilerini burada yazma. Örnek:\n            [\n                {\n                    \"year\": 2020,\n                    \"issuing_organization\": \"Udemy\",\n                    \"description\": \"Advanced Docker and Kubernetes\",\n                    \"type\": \"kurs\"\n                }\n            ]"""
            )
        else:
            query= ("""Based on the following CV text, extract certifications or certificates and trainings or courses as a list of objects with: year, issuing organization, description and type. If some informations are missing return them as null but write certificate name as description.  If certificates are not listed under a separate section, do not extract certificate-like informations. Do not extract certificate information from other sections, return certificate section as null. Do not write example in the output. Do not write education informations under that section. Example:\n            [ {\n                \"year\": 2020,\n                \"issuing_organization\": \"Udemy\",\n                \"description\": \"Advanced Docker and Kubernetes\",\n                \"type\": \"course\"\n            } ]"""
            )
        return query, CERTIFICATION_SCHEMA

    def ask_languages(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Aşağıdaki CV metnine dayanarak konuşulan dilleri ve dil yeterlilik düzeylerini name, iso_code ve fluency alanlarına sahip bir nesne listesi olarak çıkar.
                      Anadil düzeyini 6 olarak kabul eden 1 ile 6 arasında tamsayı ölçeği kullan. Farklı ölçekler kullanılmışsa (örneğin, "başlangıç", "B2", "5/5", "%80") bunları oran-orantı kullanarak 6 ölçeğine çek ve öyle yaz (örneğin 5/10 yazılmışsa 3/6'ya çevir ve çıktıya 3 yaz). Eğer bazı bilgiler eksikse null olarak döndür. Çıktıda örnek yazma.
                     Örnek: 
            [
                {
                    "name": "Fransızca",
                    "iso_code": "fr",
                    "fluency": 6
                },
                {
                    "name": "İngilizce",
                    "iso_code": "en",
                    "fluency": 3
                } 
            ]"""
            )
        else:
            query = ("""Based on the following CV text, extract spoken languages and their proficiency levels as a list of objects with: name, iso_code and fluency.
                     Use an integer scale from 1 to 6 where native level is 6. If different scales are used (for example, "beginner", "B2", "5/5", "80%"), convert them proportionally to the 1-6 scale and output the integer (for example, 5/10 -> 3/6 -> output 3). If some information is missing return null. Do not include examples in the output.
                     Example:
            [
                {
                    "name": "French",
                    "iso_code": "fr",
                    "fluency": 6
                },
                {
                    "name": "English",
                    "iso_code": "en",
                    "fluency": 3
                } 
            ]"""
            )
        return query, LANGUAGE_SCHEMA

    def ask_hobbies(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Kişisel ilgi alanlarını ve hobileri bir liste halinde çıkar: isim. Örnek: \n            [\n                \"Tenis\", \"Okuma\", \"Pasta yapma\"\n            ] """)
        else:
            query = ("""Based on the following CV text, extract hobbies and personal interests as a list of objects without header.\n             Example:\n            [\n                \"Tennis\", \"Reading\", \"Cooking\"\n            ] """)
        return query, HOBBY_SCHEMA

    def ask_awards(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Özgeçmişte belirtilen ödülleri veya tanınmaları bir liste halinde çıkar: isim, açıklama, yıl, tür. Eğer bilgiler eksikse null olarak döndür. Örnek:\n            [\n                {\n                    \"name\": \"En İyi Çalışan\",\n                    \"description\": \"Yılın en iyi çalışanı ödülü\",\n                    \"year\": 2023,\n                    \"type\": \"iş\"\n                }\n            ]""")
        else:
            query = ("""Based on the following CV text, extract awards or recognitions in the section awards as a list of objects with: name, description, year, type. If some informations are missing return them as null. Example:\n            [\n                {\n                    \"name\": \"Best Employee\",\n                    \"description\": \"Award for the best employee of the year\",\n                    \"year\": 2023,\n                    \"type\": \"work\"\n                }\n            ]""")
        return query, AWARD_SCHEMA

    def ask_references(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Eğer referans bölümü varsa referansları (özgeçmiş sahibi değil!!) ve iletişim bilgilerini (özgeçmiş sahibinin değil!!) bir nesne listesi olarak çıkar. Özgeçmiş sahibinin bilgilerini referans bilgileri olarak YAZMA. CV'deki başka herhangi bir bilgiyi burada yazma. Referansa ait reference_phone_number veya reference_email bilgisi yoksa referans olarak yazma.\n            Örnek:\n            [\n                {\n                    \"reference_name\": \"Sarah Bernhardt\",\n                    \"reference_phone_number\": \"+909876543210\",\n                    \"reference_email\": \"sarah.bernhardt@example.com\",\n                    \"reference_company\": \"Hugging Face\",\n                    \"reference_position\": \"AI Product Manager\",\n                    \"reference_type\": \"Manager\",\n                    \"reference_description\": \"Led our team in our latest AI product.\"\n                } \n            ]""")
        else:
            query = (""" Based on the following CV text, extract references (not cv owner!!) and their contact information (not cv owner's !!)as a list of object with: reference_name,reference_phone_number, reference_email,reference_company,reference_position, reference_type, reference_description. Don't write cv owner informations as reference informations. If there is no reference_phone_number or reference_email information for the reference, do not write it as a reference.\n            Example: \n            [\n                {\n                    \"reference_name\": \"Sarah Bernhardt\",\n                    \"reference_phone_number\": \"+909876543210\",\n                    \"reference_email\": \"sarah.bernhardt@example.com\",\n                    \"reference_company\": \"Hugging Face\",\n                    \"reference_position\": \"AI Product Manager\",\n                    \"reference_type\": \"Manager\",\n                    \"reference_description\": \"Led our team in our latest AI product.\"\n                } \n            ]""")
        return query, REFERENCE_SCHEMA

    def ask_projects(self, cv_text):
        language = detect(cv_text)
        if language == "tr":
            query = ("""Projeleri bir liste halinde çıkar. Her proje için şu alanları içermesini sağla: name (proje adı), description (proje açıklaması), start_date (yıl ve ay), end_date (yıl ve ay), is_current (devam ediyor mu), role (projede üstlenilen rol), technologies (kullanılan teknolojiler, liste olarak), url (varsa proje bağlantısı). Bilgiler eksikse null olarak döndür. Sadece projeler bölümünden bilgi al, diğer bölümlerden bilgi çekme.""")
        else:
            query = ("""Extract all projects from the CV as a list of objects. For each project, include: name, description, start_date (year and month), end_date (year and month), is_current, role, technologies (as a list), and url. If information is missing, return null for that field. Only extract from the projects section, do not pull from other sections.""")
        return query, PROJECT_SCHEMA