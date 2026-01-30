from dotenv import load_dotenv
import openai
from langdetect import detect

load_dotenv()

class query_resume:
    def __init__(self, api_key):
        openai.api_key = api_key

    def query_resume(self, query):
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": query}]
        )
        return response.choices[0].message.content
    
    def ask_basics(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Kişisel bilgileri bir liste halinde çıkar: first_name, middle_name, last_name, gender, emails, urls, phone_numbers, date_of_birth, address, last_work_position."""
        else:
            query = """Extract personal information as a list of objects with: first_name, middle_name, last_name, gender, emails, urls, phone_numbers, date_of_birth, address, last_work_position."""
        
        return self.query_resume(query)

    def ask_summary(self, cv_text):
        language = detect(cv_text) 
        if language == "tr":
            query = """Eğer böyle bir bölüm yoksa hiçbir şey üretme. Özgeçmişte özet bölümü varsa onu burada göster, hiçbir şey değiştirme."""
        else:
            query = """Don't make up a resume if there is not. Extract the CV summary section if there is any."""
        
        return self.query_resume(query)

    def ask_education(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Eğitim ve öğrenim geçmişini bir liste halinde çıkar: üniversite ya da lise, lokasyon, derece, departman, fakülte, başlama tarihi, bitiş tarihi, gpa."""
        else:
            query = """Extract education history as a list of objects with: university or high school as issuing_organisation, location, degree, department_name, faculty, start date, end date, gpa."""
        
        return self.query_resume(query)

    def ask_work_experience(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Profesyonel deneyim bilgilerini bir liste halinde çıkar: şirket adı, pozisyon, başlama tarihi, bitiş tarihi ve sorumlulukların açıklaması."""
        else:
            query = """Extract professional experience details as a list of objects with: company name, position, start date, end_date, and description of responsibilities."""
        
        return self.query_resume(query)

    def ask_skills(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Yetenekleri bir liste halinde çıkar: isim, seviye. Eğer bilgiler eksikse null olarak döndür."""
        else:
            query = """Extract listed skills from skills section as a list of objects. If some informations are missing return them as null."""
        
        return self.query_resume(query)

    def ask_certifications(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Sertifikaları ve eğitimleri bir liste halinde çıkar: yıl, veren kuruluş, açıklama ve tür. Eğer bilgiler eksikse null olarak döndür."""
        else:
            query = """Extract certifications or certificates and trainings as a list of objects with: year, issuing organization, description and type. If some informations are missing return them as null."""
        
        return self.query_resume(query)

    def ask_languages(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Konuşulan dilleri ve yeterlilik seviyelerini bir liste halinde çıkar: isim, iso kodu ve akıcılık."""
        else:
            query = """Extract spoken languages and their proficiency levels as a list of objects with: name, iso_code and fluency."""
        
        return self.query_resume(query)

    def ask_hobbies(self, cv_text):
        language = detect(cv_text) 
        if language == "tr":
            query = """Kişisel ilgi alanlarını ve hobileri bir liste halinde çıkar: isim."""
        else:
            query = """Extract hobbies and personal interests as a list of objects."""
        
        return self.query_resume(query)

    def ask_awards(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Özgeçmişte belirtilen ödülleri veya tanınmaları bir liste halinde çıkar: isim, açıklama, yıl, tür."""
        else:
            query = """Extract any awards or recognitions mentioned in the resume as a list of objects with: name, description, year, type."""
        
        return self.query_resume(query)

    def ask_references(self, cv_text):
        language = detect(cv_text)  
        if language == "tr":
            query = """Eğer referans bölümü varsa referansları ve iletişim bilgilerini bir nesne listesi olarak çıkar."""
        else:
            query = """Extract references and their contact information as a list of objects."""
        
        return self.query_resume(query)