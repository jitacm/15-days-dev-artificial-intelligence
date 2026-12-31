"""Source-grounded English, Hindi and Marathi FAQ retrieval."""
import unicodedata
from .utils import unavailable,read_json
from .data_sources import SOURCES

BUILTIN_FAQ=[
 {'language':'en','keywords':['recommendation','probability','confidence','prediction'],
  'answer':'This model ranks labels from an augmented dataset. A high score does not prove field suitability. Validate inputs and consult an agricultural expert.',
  'source':'CropSuggest dataset documentation and notebook model limitations'},
 {'language':'hi','keywords':['सिफारिश','फसल','विश्वास','अनुमान'],
  'answer':'यह मॉडल दिए गए डेटासेट के आधार पर फसल के लेबल सुझाता है। अधिक स्कोर वास्तविक खेत की उपयुक्तता का प्रमाण नहीं है। कृषि विशेषज्ञ से सलाह लें।',
  'source':'CropSuggest dataset documentation and notebook model limitations'},
 {'language':'mr','keywords':['शिफारस','पीक','अंदाज','विश्वास'],
  'answer':'हे मॉडेल दिलेल्या डेटासेटवर आधारित पीक लेबल सुचवते. जास्त स्कोअर म्हणजे प्रत्यक्ष शेतासाठी योग्य पीक असे सिद्ध होत नाही. कृषी तज्ज्ञांचा सल्ला घ्या.',
  'source':'CropSuggest dataset documentation and notebook model limitations'}
]

def tokens(text):
    normalized=unicodedata.normalize('NFKC',str(text)).casefold()
    return set(''.join(c if unicodedata.category(c)[0] in ('L','M','N') else ' ' for c in normalized).split())

def faq_retrieve(request,path=None):
    if not request:return unavailable('Supply language and question.')
    lang=request['language']; q=tokens(request['question'])
    if lang not in ('en','hi','mr'):return {'status':'unsupported_language','supported':['en','hi','mr']}
    knowledge=BUILTIN_FAQ+(read_json(path) if path else [])
    choices=[]
    for entry in knowledge:
        if entry['language']!=lang or not str(entry.get('source','')).strip() or not str(entry.get('answer','')).strip():continue
        keys=tokens(' '.join(entry['keywords']))
        score=len(q&keys)
        if score>0:choices.append((score,entry))
    if not choices:return {'status':'no_grounded_answer','language':lang,'note':'Add a verified knowledge entry or ask an agricultural expert.'}
    score,entry=max(choices,key=lambda item:item[0])
    return {'status':'retrieved','language':lang,'answer':entry['answer'],'source':entry['source'],
            'method':'keyword retrieval; not generative AI'}


AGRI_FAQ=[
 {'language':'en','keywords':['soil','fertilizer','health','nutrient','card'],'answer':'A Soil Health Card reports laboratory soil readings and crop-specific fertilizer and amendment advice. Use the verified card for your field; the model nutrient ratios do not replace it.','source':SOURCES['soil']['url']},
 {'language':'hi','keywords':['मिट्टी','उर्वरक','कार्ड','पोषक'],'answer':'मृदा स्वास्थ्य कार्ड में प्रयोगशाला की मिट्टी जाँच और फसल के अनुसार उर्वरक व सुधार संबंधी सलाह होती है। अपने खेत के सत्यापित कार्ड का उपयोग करें।','source':SOURCES['soil']['url']},
 {'language':'mr','keywords':['माती','खत','आरोग्य','पत्रिका'],'answer':'मृदा आरोग्य पत्रिकेत प्रयोगशाळेतील माती परीक्षण आणि पिकानुसार खत व सुधारणा सल्ला असतो. आपल्या शेताची सत्यापित पत्रिका वापरा.','source':SOURCES['soil']['url']},
 {'language':'en','keywords':['rotation','previous','diversity'],'answer':'Diversifying successive crops can support soil health and disrupt some pests. Select locally suitable crop sequences using expert advice.','source':SOURCES['rotation']['url']},
 {'language':'hi','keywords':['चक्र','बदलाव','फसल'],'answer':'फसल चक्र मिट्टी के स्वास्थ्य और कुछ कीटों के प्रबंधन में मदद कर सकता है। स्थानीय कृषि विशेषज्ञ से सही क्रम की पुष्टि करें।','source':SOURCES['rotation']['url']},
 {'language':'mr','keywords':['फेरपालट','चक्र','पीक'],'answer':'पीक फेरपालट मातीचे आरोग्य आणि काही किडींचे व्यवस्थापन सुधारण्यास मदत करू शकते. स्थानिक तज्ज्ञाकडून योग्य क्रम तपासा.','source':SOURCES['rotation']['url']},
 {'language':'en','keywords':['irrigation','water','et0'],'answer':'Crop water demand is estimated from reference evapotranspiration and a crop-stage coefficient. Soil water, effective rainfall and system efficiency must also be considered.','source':SOURCES['water']['url']},
 {'language':'hi','keywords':['सिंचाई','पानी','जल'],'answer':'फसल की पानी की जरूरत मौसम, वृद्धि अवस्था, प्रभावी वर्षा और मिट्टी में उपलब्ध पानी पर निर्भर करती है।','source':SOURCES['water']['url']},
 {'language':'mr','keywords':['सिंचन','पाणी','पाऊस'],'answer':'पिकाची पाण्याची गरज हवामान, वाढीची अवस्था, प्रभावी पाऊस आणि मातीतील पाणी यावर अवलंबून असते.','source':SOURCES['water']['url']}
]

def sourced_assistant(q, knowledge_path=None):
    if not q:return unavailable('Provide language and question.')
    lang=q['language']; terms=tokens(q['question'])
    matched=[(len(terms&tokens(' '.join(e['keywords']))),e) for e in AGRI_FAQ if e['language']==lang]
    if matched:
        score,e=max(matched,key=lambda r:r[0])
        if score:return {'status':'retrieved','language':lang,'answer':e['answer'],'source':e['source'],'method':'source-grounded multilingual retrieval'}
    return faq_retrieve(q,knowledge_path)
