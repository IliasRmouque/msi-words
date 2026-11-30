"""Text prompts: the 12 tissue classes of the zero-shot maps and the 173-term open vocabulary.

A class (or term) embedding is CONCH's zero-shot recipe: every phrasing placed in every
template, each prompt embedded and normalised, the mean normalised again.
"""

# class -> phrasings; liver resections with HCC and/or cholangiocarcinoma
CLASSES = {
    "normal liver": ["normal liver tissue", "non-tumoral liver parenchyma", "benign hepatocytes",
                     "normal hepatic parenchyma with hepatocyte plates"],
    "steatosis": ["hepatic steatosis", "fatty liver", "macrovesicular steatosis of hepatocytes"],
    "cirrhosis": ["cirrhosis", "cirrhotic liver with regenerative nodules", "liver fibrosis with bridging septa"],
    "portal tract": ["portal tract", "portal triad with a normal bile duct", "bile ductular reaction"],
    "HCC": ["hepatocellular carcinoma", "malignant hepatocytes", "hepatocellular carcinoma with trabecular architecture"],
    "CCA": ["cholangiocarcinoma", "intrahepatic cholangiocarcinoma",
            "adenocarcinoma glands in desmoplastic stroma"],
    "fibrous stroma": ["fibrous stroma", "desmoplastic stroma", "dense collagenous connective tissue"],
    "inflammation": ["inflammatory infiltrate", "dense lymphocytic infiltrate", "lymphoid aggregate"],
    "necrosis": ["necrosis", "necrotic tissue", "tumor necrosis"],
    "blood": ["blood", "hemorrhage", "red blood cells", "large blood vessel"],
    "background": ["background", "empty glass slide with no tissue", "white background"],
    "blurred": ["blurry out of focus image", "out-of-focus tissue"],
}

# CONCH's zero-shot templates (CONCH repository, prompts for its benchmarks)
TEMPLATES = ["CLASSNAME.", "a photomicrograph showing CLASSNAME.", "a photomicrograph of CLASSNAME.",
             "an image of CLASSNAME.", "an image showing CLASSNAME.", "an example of CLASSNAME.",
             "CLASSNAME is shown.", "this is CLASSNAME.", "there is CLASSNAME.",
             "a histopathological image showing CLASSNAME.", "a histopathological image of CLASSNAME.",
             "a histopathological photograph of CLASSNAME.", "a histopathological photograph showing CLASSNAME.",
             "shows CLASSNAME.", "presence of CLASSNAME.", "CLASSNAME is present.",
             "an H&E stained image of CLASSNAME.", "an H&E stained image showing CLASSNAME.",
             "an H&E image showing CLASSNAME.", "an H&E image of CLASSNAME.",
             "CLASSNAME, H&E stain.", "CLASSNAME, H&E."]

# open vocabulary: 173 terms from all organs, grouped by category
VOCABULARY = {
    "liver": [
        "normal liver parenchyma", "hepatocytes", "central vein of the liver", "portal tract", "bile duct",
        "hepatic sinusoids", "hepatic steatosis", "steatohepatitis", "cirrhosis", "bridging fibrosis",
        "regenerative nodule", "ductular reaction", "cholestasis", "interface hepatitis",
        "ballooned hepatocytes", "hepatic iron overload", "focal nodular hyperplasia", "hepatocellular adenoma",
        "hepatocellular carcinoma", "fibrolamellar carcinoma", "cholangiocarcinoma", "hepatoblastoma",
        "biliary hamartoma", "hepatic hemangioma"],
    "digestive tract": [
        "normal colonic mucosa", "small intestinal villi", "gastric mucosa", "esophageal squamous mucosa",
        "colorectal adenocarcinoma", "tubular adenoma of the colon", "signet ring cell carcinoma of the stomach",
        "Barrett esophagus", "pancreatic acinar tissue", "islets of Langerhans", "pancreatic ductal adenocarcinoma",
        "neuroendocrine tumor", "gastrointestinal stromal tumor", "gallbladder mucosa"],
    "breast": [
        "normal breast lobules", "ductal carcinoma in situ", "invasive ductal carcinoma of the breast",
        "invasive lobular carcinoma", "fibroadenoma"],
    "lung": [
        "alveolar lung parenchyma", "bronchial epithelium", "lung adenocarcinoma", "squamous cell carcinoma of the lung",
        "small cell lung carcinoma", "pneumonia"],
    "kidney and urinary tract": [
        "renal glomeruli", "renal tubules", "clear cell renal cell carcinoma", "papillary renal cell carcinoma",
        "urothelium", "urothelial carcinoma"],
    "male genital": ["prostate glands", "prostatic adenocarcinoma", "seminiferous tubules", "seminoma"],
    "female genital": [
        "endometrium", "ovarian stroma", "high-grade serous carcinoma", "cervical squamous epithelium",
        "placental villi"],
    "skin": [
        "epidermis", "dermis", "melanoma", "basal cell carcinoma", "cutaneous squamous cell carcinoma",
        "melanocytic nevus", "hair follicle", "sebaceous glands"],
    "endocrine and head and neck": [
        "thyroid follicles", "papillary thyroid carcinoma", "salivary gland", "adrenal cortex", "tonsil"],
    "lymphoid and blood": [
        "lymph node", "germinal center", "lymphoma", "diffuse large B-cell lymphoma", "bone marrow",
        "spleen red pulp", "metastatic carcinoma in a lymph node"],
    "nervous system": [
        "brain white matter", "gray matter with neurons", "glioblastoma", "meningioma", "peripheral nerve"],
    "soft tissue and bone": [
        "adipose tissue", "skeletal muscle", "smooth muscle", "bone", "cartilage", "sarcoma",
        "leiomyosarcoma", "liposarcoma", "lipoma", "schwannoma"],
    "stroma and vessels": [
        "fibrous stroma", "desmoplastic stroma", "dense collagen", "loose connective tissue", "granulation tissue",
        "scar tissue", "hyalinized stroma", "myxoid stroma", "blood vessel", "artery", "vein", "capillaries",
        "thrombus", "hemorrhage", "red blood cells", "lymphatic vessel"],
    "inflammation": [
        "acute inflammation with neutrophils", "chronic inflammation with lymphocytes", "lymphoid aggregate",
        "granuloma", "abscess", "eosinophils", "macrophages", "foreign body giant cells", "plasma cells",
        "tumor-infiltrating lymphocytes"],
    "degenerative and deposits": [
        "coagulative necrosis", "tumor necrosis", "apoptotic cells", "calcification", "amyloid", "mucin",
        "keratin pearls", "fibrin", "edema", "cyst", "hemosiderin-laden macrophages", "bile pigment"],
    "tumour features": [
        "carcinoma", "adenocarcinoma", "poorly differentiated carcinoma", "well differentiated tumor",
        "glandular structures", "solid sheets of tumor cells", "trabecular architecture", "mitotic figures",
        "nuclear pleomorphism", "tumor budding", "perineural invasion", "vascular invasion",
        "papillary architecture", "cribriform pattern", "clear cells", "spindle cells", "giant cells",
        "metastatic adenocarcinoma"],
    "stains": [
        "immunohistochemistry with brown staining", "Masson trichrome stain", "periodic acid-Schiff stain",
        "reticulin stain"],
    "artefacts": [
        "background", "empty glass slide", "blurry out of focus image", "tissue fold", "crush artifact",
        "cautery artifact", "air bubble", "pen marking", "dust and debris", "torn tissue", "thick section",
        "faded staining", "knife chatter artifact", "freezing artifact"],
}

TERMS = [term for terms in VOCABULARY.values() for term in terms]
CATEGORIES = [category for category, terms in VOCABULARY.items() for _ in terms]
THREE = ("normal liver", "CCA", "HCC")       # the classes scored against NTL / CCA / HCC
