NEGATIVE_PROMPT = {
    'POG': 'human woman man body face fashion trendy',
    'movie': 'lowres, blurry, out of frame, cropped, jpeg artifacts, duplicate face, extra limbs, deformed, mutated, watermark, text, logo, signature, username, nsfw, nudity, low detail, 3d render, cartoon, anime, low quality, worst quality',
    'emoticon': 'Bad Artist, Worst Quality, Low Quality, Bad Hands-5, Low Resolution, Bad Anatomy, Bad Hands, Text, Watermark, Worst Quality, Low Quality, Blurry, Extra Limbs'
}

STYLE_PROMPT = {
    'POG':  "The assistant is helping the human generate keywords of shopper's interests.\
            ### Human: A shopper has bought some products.\
            Please provide <Keyword_num/> distinctive keywords in English that describe shoppers interests in theme, color, material, or appearance style, excluding specific product types such as skirts or pants.\
            The example of output is \"1. masculine 2. cute 3. cartoon ...\" ### Human: The description is \"<Items/>\". ###Assistant: The English keywords are ",
    'movie': "The assistant is helping the human generate keywords of movie lover's interests.\
             ### Human: A person watched some movies.\
             Please provide <Keyword_num/> keywords to describe his movie interests. And order them by the importance of the keywords.\
             The example of output is \"The keywords are: 1. Keyword1. 2. Keyword2. 3. Keyword3.\"\
             ### Human: The movies and their information are \"<Items/>\". \
             ### Assistant: The keywords are: ",
}

STYLE_PROMPT_SOFT = {
    'POG' : "### Human: A shopper has bought the following products: \"<Items/>\" .\
             Please describe his interests.\
             ###Assistant: ",
    'movie': "### Human: A person watched the following movies \"<Items/>\" .\
              Please describe his movie interests.\
              ### Assistant: "
}

TARGET_PROMPT = { # \n- Description: \"<Intro/>\"\
    'POG': "### Human: You are an expert in product design and visual analysis. \
            Please analyze the given image and product information separately.\
            \n\nProduct Information:\
            \n- Title: \"<Title/>\"\
            \n- Category: \"<Genre/>\"\
            \n- Keywords: \"<Keyword/>\"\
            \n\nTasks:\
            \n1. Analyze ONLY the image to create a caption describing what you see visually in detail\
            \n2. Based ONLY on the text information above, provide <Keyword_num/> design keywords (describe in keywords without explaining, order by importance)\
            \n\nFormat your response exactly as follows:\
            \nThe caption is: [Visual description of the image only]\
            \nThe keywords are:\
            \n1. [keyword 1]\
            \n2. [keyword 2]\
            \n3. [keyword 3]\
            \n... continue for <Keyword_num/> keywords\
            \n\n### Assistant: ",

    'movie': "### Human: You are an expert in movie poster analysis and film content analysis. \
             Please analyze the given movie poster image and text information separately.\
             \n\nMovie Information:\
             \n- Title: \"<Title/>\"\
             \n- Overview: \"<Intro/>\"\
             \n- Genre: \"<Genre/>\"\
             \n- Existing Keywords: \"<Keyword/>\"\
             \n\nTasks:\
             \n1. Analyze ONLY the poster image to create a caption describing visual elements in the poster image.\
             \n2. Based ONLY on the text information above, provide <Keyword_num/> keywords that describe the movie content (describe in keywords without explaining)\
             \n\nImportant: Character names should be excluded from keywords.\
             \n\nFormat your response exactly as follows:\
             \nThe caption is: [Visual description of the poster image only]\
             \nThe keywords are:\
             \n1. [keyword 1]\
             \n2. [keyword 2]\
             \n3. [keyword 3]\
             \n... continue for <Keyword_num/> keywords\
             \n\n### Assistant: "
}