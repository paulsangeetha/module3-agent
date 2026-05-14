from __future__ import annotations

from typing import Any


LANGUAGE_NAMES = {
    "english": "English",
    "tamil": "Tamil",
    "kannada": "Kannada",
}

DISEASE_TEXT = {
    "english": {
        "DENGUE": "dengue",
        "CHOLERA / DIARRHOEA": "diarrhoea or cholera",
        "MALARIA": "malaria",
        "RESPIRATORY OUTBREAK": "respiratory illness",
        "UNKNOWN CLUSTER": "a health cluster",
    },
    "tamil": {
        "DENGUE": "டெங்கு",
        "CHOLERA / DIARRHOEA": "வயிற்றுப்போக்கு அல்லது காலரா",
        "MALARIA": "மலேரியா",
        "RESPIRATORY OUTBREAK": "சுவாச நோய்",
        "UNKNOWN CLUSTER": "சுகாதார நோய் தொகுப்பு",
    },
    "kannada": {
        "DENGUE": "ಡೆಂಗ್ಯೂ",
        "CHOLERA / DIARRHOEA": "ಅತಿಸಾರ ಅಥವಾ ಕಾಲರಾ",
        "MALARIA": "ಮಲೇರಿಯಾ",
        "RESPIRATORY OUTBREAK": "ಉಸಿರಾಟ ಸಂಬಂಧಿತ ರೋಗ",
        "UNKNOWN CLUSTER": "ಆರೋಗ್ಯ ಗುಂಪು",
    },
}

PRECAUTIONS = {
    "english": {
        "DENGUE": "Remove stagnant water, use mosquito protection, and visit the nearest PHC if fever continues.",
        "CHOLERA / DIARRHOEA": "Drink boiled or safe water, wash hands, use ORS for dehydration risk, and visit the nearest PHC for severe symptoms.",
        "MALARIA": "Use mosquito nets, avoid mosquito bites, and visit the nearest PHC if fever with chills occurs.",
        "RESPIRATORY OUTBREAK": "Use a mask in crowded places, cover coughs, wash hands, and visit the nearest PHC for breathing difficulty.",
        "UNKNOWN CLUSTER": "Follow local health worker advice, maintain hygiene, and visit the nearest PHC for severe symptoms.",
    },
    "tamil": {
        "DENGUE": "நின்ற நீரை அகற்றவும், கொசு பாதுகாப்பைப் பயன்படுத்தவும், காய்ச்சல் தொடர்ந்தால் அருகிலுள்ள PHC-க்கு செல்லவும்.",
        "CHOLERA / DIARRHOEA": "காய்ச்சிய அல்லது பாதுகாப்பான நீர் குடிக்கவும், கைகளை கழுவவும், நீரிழப்பு அபாயத்திற்கு ORS பயன்படுத்தவும், கடுமையான அறிகுறிகள் இருந்தால் அருகிலுள்ள PHC-க்கு செல்லவும்.",
        "MALARIA": "கொசு வலை பயன்படுத்தவும், கொசு கடியிலிருந்து பாதுகாக்கவும், நடுக்கத்துடன் காய்ச்சல் இருந்தால் அருகிலுள்ள PHC-க்கு செல்லவும்.",
        "RESPIRATORY OUTBREAK": "கூட்டமான இடங்களில் முகக்கவசம் பயன்படுத்தவும், இருமும்போது வாயை மூடவும், கைகளை கழுவவும், மூச்சுத்திணறல் இருந்தால் அருகிலுள்ள PHC-க்கு செல்லவும்.",
        "UNKNOWN CLUSTER": "உள்ளூர் சுகாதார பணியாளர்களின் ஆலோசனையை பின்பற்றவும், சுகாதாரத்தை பேணவும், கடுமையான அறிகுறிகள் இருந்தால் அருகிலுள்ள PHC-க்கு செல்லவும்.",
    },
    "kannada": {
        "DENGUE": "ನಿಂತ ನೀರನ್ನು ತೆಗೆದುಹಾಕಿ, ಸೊಳ್ಳೆ ರಕ್ಷಣೆಯನ್ನು ಬಳಸಿ, ಜ್ವರ ಮುಂದುವರಿದರೆ ಹತ್ತಿರದ PHC ಗೆ ಭೇಟಿ ನೀಡಿ.",
        "CHOLERA / DIARRHOEA": "ಕುದಿಸಿದ ಅಥವಾ ಸುರಕ್ಷಿತ ನೀರನ್ನು ಕುಡಿಯಿರಿ, ಕೈಗಳನ್ನು ತೊಳೆಯಿರಿ, ದೇಹದ ನೀರಿನ ಕೊರತೆ ಅಪಾಯಕ್ಕೆ ORS ಬಳಸಿ, ತೀವ್ರ ಲಕ್ಷಣಗಳಿದ್ದರೆ ಹತ್ತಿರದ PHC ಗೆ ಭೇಟಿ ನೀಡಿ.",
        "MALARIA": "ಸೊಳ್ಳೆ ಜಾಲ ಬಳಸಿ, ಸೊಳ್ಳೆ ಕಚ್ಚುವುದನ್ನು ತಪ್ಪಿಸಿ, ಚಳಿಯೊಂದಿಗೆ ಜ್ವರ ಬಂದರೆ ಹತ್ತಿರದ PHC ಗೆ ಭೇಟಿ ನೀಡಿ.",
        "RESPIRATORY OUTBREAK": "ಜನಸಂದಣಿ ಸ್ಥಳಗಳಲ್ಲಿ ಮಾಸ್ಕ್ ಬಳಸಿ, ಕೆಮ್ಮುವಾಗ ಬಾಯಿ ಮುಚ್ಚಿ, ಕೈಗಳನ್ನು ತೊಳೆಯಿರಿ, ಉಸಿರಾಟ ತೊಂದರೆ ಇದ್ದರೆ ಹತ್ತಿರದ PHC ಗೆ ಭೇಟಿ ನೀಡಿ.",
        "UNKNOWN CLUSTER": "ಸ್ಥಳೀಯ ಆರೋಗ್ಯ ಕಾರ್ಯಕರ್ತರ ಸಲಹೆ ಪಾಲಿಸಿ, ಸ್ವಚ್ಛತೆ ಕಾಪಾಡಿ, ತೀವ್ರ ಲಕ್ಷಣಗಳಿದ್ದರೆ ಹತ್ತಿರದ PHC ಗೆ ಭೇಟಿ ನೀಡಿ.",
    },
}

DHO_ACTIONS = {
    "english": {
        "WATCH": "Monitor PHC reports closely and verify affected villages through ASHA supervisors.",
        "WARNING": "Deploy a rapid response team and start field verification in affected PHC areas.",
        "CRITICAL": "Escalate immediately to the State Health Department and activate district response teams.",
    },
    "tamil": {
        "WATCH": "PHC அறிக்கைகளை நெருக்கமாக கண்காணித்து, ASHA மேற்பார்வையாளர்கள் மூலம் பாதிக்கப்பட்ட கிராமங்களை சரிபார்க்கவும்.",
        "WARNING": "விரைவு நடவடிக்கை குழுவை அனுப்பி, பாதிக்கப்பட்ட PHC பகுதிகளில் கள சரிபார்ப்பை தொடங்கவும்.",
        "CRITICAL": "உடனடியாக மாநில சுகாதாரத் துறைக்கு உயர்த்தி, மாவட்ட நடவடிக்கை குழுக்களை செயல்படுத்தவும்.",
    },
    "kannada": {
        "WATCH": "PHC ವರದಿಗಳನ್ನು ನಿಕಟವಾಗಿ ಗಮನಿಸಿ ಮತ್ತು ASHA ಮೇಲ್ವಿಚಾರಕರ ಮೂಲಕ ಬಾಧಿತ ಗ್ರಾಮಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.",
        "WARNING": "ವೇಗದ ಪ್ರತಿಕ್ರಿಯಾ ತಂಡವನ್ನು ನಿಯೋಜಿಸಿ ಮತ್ತು ಬಾಧಿತ PHC ಪ್ರದೇಶಗಳಲ್ಲಿ ಕ್ಷೇತ್ರ ಪರಿಶೀಲನೆ ಪ್ರಾರಂಭಿಸಿ.",
        "CRITICAL": "ತಕ್ಷಣ ರಾಜ್ಯ ಆರೋಗ್ಯ ಇಲಾಖೆಗೆ ಮೇಲ್ದರ್ಜೆಗೆ ಕಳುಹಿಸಿ ಮತ್ತು ಜಿಲ್ಲಾ ಪ್ರತಿಕ್ರಿಯಾ ತಂಡಗಳನ್ನು ಸಕ್ರಿಯಗೊಳಿಸಿ.",
    },
}


def generate_dho_mobile_message(alert: dict[str, Any], language: str) -> str:
    disease = DISEASE_TEXT[language].get(alert["likely_disease"], alert["likely_disease"])
    action = DHO_ACTIONS[language].get(alert["alert_level"], alert["recommended_action"])
    if language == "tamil":
        return (
            f"DHO அவசர எச்சரிக்கை: {alert['district']} மாவட்டத்தில் {disease} "
            f"{alert['alert_level']} அபாயம், மதிப்பெண் {alert['risk_score']}. "
            f"பரிந்துரை: {action}"
        )
    if language == "kannada":
        return (
            f"DHO ತುರ್ತು ಎಚ್ಚರಿಕೆ: {alert['district']} ಜಿಲ್ಲೆಯಲ್ಲಿ {disease} "
            f"{alert['alert_level']} ಅಪಾಯ, ಅಂಕ {alert['risk_score']}. "
            f"ಶಿಫಾರಸು: {action}"
        )
    return (
        f"DHO urgent alert: {alert['district']} has {alert['alert_level']} risk of "
        f"{disease}, score {alert['risk_score']}. Recommended action: "
        f"{action}"
    )


def generate_citizen_advisory(alert: dict[str, Any], language: str) -> str:
    disease = DISEASE_TEXT[language].get(alert["likely_disease"], alert["likely_disease"])
    precaution = PRECAUTIONS[language].get(alert["likely_disease"], PRECAUTIONS[language]["UNKNOWN CLUSTER"])
    if language == "tamil":
        return (
            f"பொது சுகாதார அறிவுரை: {alert['district']} மாவட்டத்தில் இந்த வாரம் {disease} தொடர்பான "
            f"சுகாதார எச்சரிக்கை உள்ளது. {precaution} உதவிக்கு 104 அழைக்கவும்."
        )
    if language == "kannada":
        return (
            f"ಸಾರ್ವಜನಿಕ ಆರೋಗ್ಯ ಸಲಹೆ: {alert['district']} ಜಿಲ್ಲೆಯಲ್ಲಿ ಈ ವಾರ {disease} ಸಂಬಂಧಿತ "
            f"ಆರೋಗ್ಯ ಎಚ್ಚರಿಕೆ ಇದೆ. {precaution} ಸಹಾಯಕ್ಕಾಗಿ 104 ಗೆ ಕರೆ ಮಾಡಿ."
        )
    return (
        f"Public health advisory: {alert['district']} has a {disease}-related health alert "
        f"this week. {precaution} For help, call 104."
    )
