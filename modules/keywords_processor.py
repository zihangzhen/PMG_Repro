import re
import torch
from typing import List, Dict, Tuple, Optional, Any
from pmg.utils.model_utils import construct_message_for_llm, generate_response_by_llm
from pmg.modules.prompts import TARGET_PROMPT, STYLE_PROMPT_SOFT, STYLE_PROMPT
from pmg.modules.config_manager import ConfigManager


class KeywordsProcessor:
    """
    处理关键词生成、缓存和提示词创建的工具类
    重构后分离各种关键词获取逻辑，方便trainer调用
    """

    def __init__(self, config: ConfigManager, printer=None, seed: Optional[int] = None):
        self.model_config = config.model
        self.data_config = config.data
        self.printer = printer
        self.seed = seed
        self.scene = self.data_config.scene

    # ==================== 主要接口方法 ====================

    def get_soft_prompt(self, user_history_items: List[Dict], target_item: Dict) -> str:
        """
        获取软提示词

        Args:
            user_history_items: 用户历史项目列表
            target_item: 目标项目信息

        Returns:
            str: 软提示词
        """
        if user_history_items:
            history_text_list = [self._process_history_item(item) for item in user_history_items]
            history_text = ' '.join(history_text_list)
        else:
            history_text = "User has no previous movie history."

        prompt = STYLE_PROMPT_SOFT[self.scene].replace('<Items/>', history_text)
        return ' '.join(prompt.split())

    def generate_style_keywords(self, user_history_items: List[Dict], llama_model, llama_tokenizer, device) -> List[str]:
        """
        使用LLM生成风格关键词
        """
        # 处理历史项目文本
        items_text = ' '.join(['%d. %s' % (i+1, self._process_history_item(item))
                              for i, item in enumerate(user_history_items)])

        # 构建提示词
        style_keyword_num = getattr(self.model_config, 'style_keyword_num', 10)
        prompt = STYLE_PROMPT[self.scene].replace('<Keyword_num/>', str(style_keyword_num)).replace('<Items/>', items_text)

        # 生成响应
        response = self._generate_response(prompt, None, llama_model, llama_tokenizer)

        # 解析关键词
        return self._parse_keywords(response, style_keyword_num)

    def generate_target_keywords(self, target_item: Dict, llama_model, llama_tokenizer, device) -> Tuple[str, List[str], bool]:
        """
        使用LLM生成目标关键词和描述

        Returns:
            Tuple[caption, keywords, is_successful]
        """
        # 准备文本信息
        title = target_item.get('name', target_item.get('title', ''))
        intro = target_item.get('overview', '') if self.scene == 'movie' else ""
        genre = target_item.get('genres', [])
        keywords = target_item.get('keywords', [])
        image =  target_item.get('poster_path', '')
        print(f"title: {title},  image: {image}")
        if isinstance(genre, list):
            genre = ', '.join(genre)
        if isinstance(keywords, list):
            keywords = ', '.join(keywords)

        if self.scene != 'movie' and self.scene != 'POG':
            if self.printer:
                self.printer.print_warning(f"未知的场景类型: {self.scene}")
            return '', [], False

        # 构建提示词
        target_keyword_num = getattr(self.model_config, 'target_keyword_num', 10)
        prompt = TARGET_PROMPT[self.scene].replace('<Title/>', title)\
                                         .replace('<Intro/>', intro)\
                                         .replace('<Genre/>', genre)\
                                         .replace('<Keyword/>', keywords)\
                                         .replace('<Keyword_num/>', str(target_keyword_num))

        # 生成响应
        response = self._generate_response(prompt, image, llama_model, llama_tokenizer, use_api=True)
        # self.printer.print_info(f"LLM response: {response}")

        # 解析响应
        return self._parse_target_response(response, target_keyword_num)

    def _generate_response(self, prompt: str, image, llama_model, llama_tokenizer, use_api=False) -> str:
        """
        使用LLM生成文本
        """
        # 如果输入包含图片，使用硅基流动API的Qwen模型
        if image is not None and use_api:
            from pmg.modules.siliconflow_client import create_client

            # 创建硅基流动客户端
            client = create_client()

            # 使用Qwen视觉模型进行图像理解
            response = client.image_understanding(
                image_path=image,
                prompt=prompt,
                model="Pro/Qwen/Qwen2.5-VL-7B-Instruct",
                seed=self.seed,
                temperature=0.0  # 设置温度为0确保确定性输出
            )

            return response
        else:
            # 没有图片时，使用原有的本地模型处理
            messages = construct_message_for_llm(prompt, image, model_type="LLAMA")
            response = generate_response_by_llm(messages, llama_model, None, llama_tokenizer)
            return response

    # ==================== 辅助方法 ====================
    def _parse_keywords(self, response: str, max_keywords: int) -> List[str]:
        """
        解析关键词响应，专注于提取单个关键词而不是完整语句
        """
        keywords = []
        try:
            # 方法1: 尝试匹配编号格式的关键词
            patterns = [
                r'\d+\.\s*\*\*([^*]+)\*\*',  # 匹配 "1. **Drama**" 格式
                r'\d+\.\s*([a-zA-Z\s\'-]+)',  # 匹配 "1. Drama" 格式
                r'\d+\)\s*\*\*([^*]+)\*\*',   # 匹配 "1) **Drama**" 格式
                r'\d+\)\s*([a-zA-Z\s\'-]+)',  # 匹配 "1) Drama" 格式
            ]

            for pattern in patterns:
                matches = re.findall(pattern, response)
                if matches:
                    # 提取关键词并进一步分割
                    for match in matches:
                        extracted_keywords = self._extract_keywords_from_text(match.strip())
                        keywords.extend(extracted_keywords)
                    break

            # 方法2: 如果没有匹配到编号格式，尝试按行分割
            if not keywords:
                lines = response.strip().split('\n')
                for line in lines:
                    line = line.strip()
                    if line:
                        # 去除可能的前缀
                        for prefix in ['- ', '* ', '• ']:
                            if line.startswith(prefix):
                                line = line[len(prefix):].strip()

                        # 去除markdown格式
                        line = re.sub(r'\*\*([^*]+)\*\*', r'\1', line)
                        line = re.sub(r'\*([^*]+)\*', r'\1', line)

                        # 去除编号
                        line = re.sub(r'^\d+[\.\)\s]*', '', line)

                        if line and not line.lower().startswith(('the keywords', 'keywords', 'assistant', 'human')):
                            # 从每行中提取关键词
                            extracted_keywords = self._extract_keywords_from_text(line)
                            keywords.extend(extracted_keywords)

            # 方法3: 如果仍然没有关键词，尝试从整个响应中提取
            if not keywords:
                keywords = self._extract_keywords_from_text(response)

            # 清理和去重关键词
            keywords = self._clean_and_deduplicate_keywords(keywords)

            # 限制关键词数量
            if len(keywords) > max_keywords:
                keywords = keywords[:max_keywords]

        except Exception as e:
            if self.printer:
                self.printer.print_error(f"解析style keywords失败: {e}")
            keywords = []

        return keywords

    def _extract_keywords_from_text(self, text: str) -> List[str]:
        """
        从文本中提取关键词，分割复合词组
        """
        if not text or not text.strip():
            return []

        keywords = []

        # 按常见分隔符分割
        separators = [',', ';', '/', '|', '&', ' and ', ' or ', '，', '；']
        parts = [text]

        for sep in separators:
            new_parts = []
            for part in parts:
                new_parts.extend([p.strip() for p in part.split(sep) if p.strip()])
            parts = new_parts

        # 进一步处理每个部分
        for part in parts:
            part = part.strip()
            if part:
                # 去除括号内容
                part = re.sub(r'\([^)]*\)', '', part).strip()
                # 去除引号
                part = part.strip('"\'\'\'')
                # 去除多余空格
                part = re.sub(r'\s+', ' ', part).strip()

                # 只保留有意义的关键词（长度大于1，包含字母，且词数不超过2个）
                word_count = len(part.split())
                if len(part) > 1 and re.search(r'[a-zA-Z]', part) and word_count <= 2:
                    keywords.append(part)

        return keywords

    def _clean_and_deduplicate_keywords(self, keywords: List[str]) -> List[str]:
        """
        清理和去重关键词
        """
        if not keywords:
            return []

        cleaned_keywords = []
        seen = set()

        for kw in keywords:
            if isinstance(kw, str) and kw.strip():
                # 清理关键词
                cleaned_kw = kw.strip()
                # 去除特殊字符，但保留连字符和空格
                cleaned_kw = re.sub(r'[^\w\s-]', '', cleaned_kw)
                cleaned_kw = re.sub(r'\s+', ' ', cleaned_kw).strip()

                # 检查长度和内容
                if (len(cleaned_kw) > 2 and
                    cleaned_kw.lower() not in seen and
                    not cleaned_kw.lower().startswith(('the ', 'a ', 'an ')) and
                    re.search(r'[a-zA-Z]', cleaned_kw)):

                    seen.add(cleaned_kw.lower())
                    cleaned_keywords.append(cleaned_kw)

        return cleaned_keywords

    def _parse_target_response(self, response: str, max_keywords: int) -> Tuple[str, List[str], bool]:
        """
        解析目标响应，提取描述和关键词
        """
        caption = ""
        keywords = []

        try:
            # 使用正则表达式进行更灵活的解析，不考虑大小写
            caption_markers_re = r"(the caption is:|caption:|The caption is:|Caption:)"
            keywords_markers_re = r"(the keywords are:|keywords:|The keywords are:|Keywords:)"

            caption_match = re.search(caption_markers_re, response, re.IGNORECASE)
            keywords_match = re.search(keywords_markers_re, response, re.IGNORECASE)

            if caption_match and keywords_match:
                caption_text = response[caption_match.end():keywords_match.start()]
                keywords_text = response[keywords_match.end():]
            elif caption_match:
                caption_text = response[caption_match.end():]
                keywords_text = ""
            else:
                # 如果没有找到标记，尝试整体解析
                caption_text = response
                keywords_text = ""

            # 清理caption
            caption = caption_text.strip().strip('[]')

            # 解析关键词
            keywords = self._parse_keywords(keywords_text, max_keywords=max_keywords)

        except Exception as e:
            if self.printer:
                self.printer.print_warning(f"解析targetPrompt响应时出错: {response}")
                self.printer.print_warning(f"异常: {e}")
            return response.strip(), [], False  # 发生错误时将整个响应作为caption返回

        is_successful = bool(caption and keywords)
        return caption, keywords, is_successful

    def _process_history_item(self, item: Dict) -> str:
        """
        处理单个历史项目为描述字符串
        """
        name = item.get('name', item.get('title', ''))
        genre = item.get('genre', item.get('genres', []))
        if isinstance(genre, list):
            genre = ', '.join(genre)

        if 'keywords' in item and isinstance(item['keywords'], list) and len(item['keywords']) > 0:
            return f"{name}({genre}): {', '.join(item['keywords'])}."
        else:
            return f"{name}({genre})."

    def clean_keywords(self, keywords: List[str], max_count: int = 20) -> List[str]:
        """
        清理和限制关键词数量
        """
        if not keywords:
            return []

        # 清理关键词
        cleaned_keywords = []
        for kw in keywords:
            if isinstance(kw, str) and kw.strip():
                # 移除特殊字符和多余空格
                cleaned_kw = re.sub(r'[^\w\s-]', '', kw.strip())
                if cleaned_kw and len(cleaned_kw) > 1:
                    cleaned_keywords.append(cleaned_kw)

        # 去重并保持顺序
        seen = set()
        unique_keywords = []
        for kw in cleaned_keywords:
            if kw.lower() not in seen:
                seen.add(kw.lower())
                unique_keywords.append(kw)

        return unique_keywords[:max_count]  # 限制为指定数量的关键词