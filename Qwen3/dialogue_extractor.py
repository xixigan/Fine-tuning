import json
import re
import os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# ==================== 1. 智能文本切分器（防切断对话） ====================

class TextChunker:
    """
    将长文本切成适合LLM处理的块
    关键：不在对话中间切断，优先在段落/章节边界切分
    """
    
    def __init__(self, max_chunk_size: int = 3000, overlap_size: int = 200):
        self.max_size = max_chunk_size  # 每块最大字符数
        self.overlap = overlap_size     # 块间重叠（保持上下文）
    
    def chunk(self, text: str) -> List[str]:
        """主切分函数"""
        # 先按章节切分（如果有明确章节标题）
        chapters = self._split_by_chapter(text)
        
        chunks = []
        for chapter in chapters:
            if len(chapter) <= self.max_size:
                chunks.append(chapter)
            else:
                # 长章节内部再切分
                sub_chunks = self._split_long_text(chapter)
                chunks.extend(sub_chunks)
        return chunks
    
    def _split_by_chapter(self, text: str) -> List[str]:
        """按章节标题切分（支持回目格式）"""
        # 匹配：第X回、Chapter X、第X章等
        pattern = r'([第][一二三四五六七八九十百千]+[回章节][\s]?[^\n]+|Chapter\s+\d+[^\n]*)'
        
        parts = re.split(f'({pattern})', text)
        if len(parts) == 1:
            return [text]  # 没找到章节，返回全文
        
        chapters = []
        for i in range(1, len(parts), 2):
            if i+1 < len(parts):
                title = parts[i].strip()
                content = parts[i+1].strip()
                chapters.append(f"{title}\n{content}")
        return chapters
    
    def _split_long_text(self, text: str) -> List[str]:
        """切分长文本，优先在对话边界切分"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.max_size
            
            if end >= len(text):
                chunks.append(text[start:])
                break
            
            # 寻找最佳切分点（优先在段落结束处）
            split_point = self._find_split_point(text, start, end)
            
            chunk = text[start:split_point]
            chunks.append(chunk)
            
            # 下一块起始位置（带上文重叠）
            start = max(start, split_point - self.overlap)
        
        return chunks
    
    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """寻找最佳切分点：段落结束 > 对话结束 > 句子结束"""
        search_text = text[start:end+100]  # 往后多看一点
        
        # 1. 优先在段落结束（\n\n）
        para_end = search_text.rfind('\n\n', -100)
        if para_end != -1:
            return start + para_end
        
        # 2. 其次在完整对话后（引号闭合）
        # 找最后一个完整对话（以。" 或 。" 或 ？' 等结束）
        dialogue_pattern = r'[”"’\'」][，。！？]'
        matches = list(re.finditer(dialogue_pattern, search_text))
        if matches:
            last_match = matches[-1]
            return start + last_match.end()
        
        # 3. 最后在句子结束（。！？）
        for char in ['。', '！', '？', '\n']:
            pos = search_text.rfind(char, -50)
            if pos != -1:
                return start + pos + 1
        
        return end

# ==================== 2. LLM对话抽取器 ====================

@dataclass
class DialogueExtraction:
    """单次抽取结果"""
    character: str
    content: str
    emotion: Optional[str] = None
    action: Optional[str] = None  # 说话时的动作，如"笑道"

class LLMDialogueExtractor:
    """使用大模型提取对话"""
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, model: str = "gpt-4o-mini", mock_mode: bool = False):
        self.mock_mode = mock_mode
        if not mock_mode:
            self.client = OpenAI(
                api_key=api_key or os.getenv("OPENAI_API_KEY"),
                base_url=base_url or os.getenv("OPENAI_BASE_URL")
            )
        self.model = model
    
    def build_prompt(self, text_chunk: str) -> str:
        """构建抽取Prompt"""
        return f"""请从以下小说文本中提取所有角色对话。

任务要求：
1. 识别说话人（角色名），统一使用标准名（如"孙悟空"而非"行者"或"大圣"，除非原文明确用别名）
2. 提取对话内容（去除引号，保留原文）
3. 识别说话时的情绪/语气（如：开心、生气、讽刺、悲伤等）
4. 识别伴随的动作描述（如："笑道"、"怒道"、"低声道"等）
5. 注意：只提取双引号「」或""内的直接对话，不要提取叙述性文字

输出格式（严格JSON数组）：
[
  {{
    "character": "角色名",
    "content": "对话内容",
    "emotion": "情绪（如开心/生气/平静等）",
    "action": "动作描述（如笑道/怒道/低声道，没有则留空）"
  }}
]

文本内容：
{text_chunk}

请只输出JSON数组，不要添加任何解释或markdown代码块标记："""
    
    def extract_chunk(self, text_chunk: str, chunk_id: int = 0) -> List[DialogueExtraction]:
        """处理单个文本块"""
        if self.mock_mode:
            # 模拟模式：返回模拟数据
            import random
            sample_dialogues = [
                {"character": "孙悟空", "content": "师父，妖怪来了！", "emotion": "警觉", "action": "大喊道"},
                {"character": "唐僧", "content": "悟空，不可伤及无辜。", "emotion": "慈悲", "action": "劝说道"},
                {"character": "猪八戒", "content": "师兄，我看还是快跑吧！", "emotion": "害怕", "action": "慌张地说"},
                {"character": "沙僧", "content": "大师兄说得对，我们保护师父要紧。", "emotion": "坚定", "action": "点头道"}
            ]
            # 随机选择几个对话作为模拟结果
            selected = random.sample(sample_dialogues, min(3, len(sample_dialogues)))
            results = []
            for item in selected:
                results.append(DialogueExtraction(
                    character=item["character"],
                    content=item["content"],
                    emotion=item.get("emotion"),
                    action=item.get("action")
                ))
            print(f"Chunk {chunk_id}: extracted {len(results)} dialogues (mock)")
            return results
        else:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是专业的小说对话分析助手，擅长精准提取角色对话。"},
                        {"role": "user", "content": self.build_prompt(text_chunk)}
                    ],
                    temperature=0.1,
                    max_tokens=2000
                )
                
                content = response.choices[0].message.content
                
                # 清理可能的markdown标记
                content = re.sub(r'```json\s*', '', content)
                content = re.sub(r'```\s*', '', content)
                
                data = json.loads(content)
                
                # 转换为对象列表
                results = []
                for item in data:
                    if item.get("character") and item.get("content"):
                        results.append(DialogueExtraction(
                            character=item["character"],
                            content=item["content"],
                            emotion=item.get("emotion"),
                            action=item.get("action")
                        ))
                
                print(f"Chunk {chunk_id}: extracted {len(results)} dialogues")
                return results
                
            except Exception as e:
                print(f"Chunk {chunk_id} error: {e}")
                print(f"Raw response: {content if 'content' in locals() else 'N/A'}")
                return []
    
    def extract_all(self, chunks: List[str], max_workers: int = 5, delay: float = 0.5) -> List[DialogueExtraction]:
        """
        并发处理所有文本块
        delay: 每批请求间隔（防限流）
        """
        all_results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_id = {
                executor.submit(self.extract_chunk, chunk, i): i 
                for i, chunk in enumerate(chunks)
            }
            
            for future in as_completed(future_to_id):
                chunk_id = future_to_id[future]
                try:
                    results = future.result()
                    all_results.extend(results)
                    time.sleep(delay)  # 简单限流
                except Exception as e:
                    print(f"Chunk {chunk_id} failed: {e}")
        
        return all_results

# ==================== 3. 构建Alpaca数据集 ====================

class CharacterDatasetBuilder:
    """构建角色微调数据集（Alpaca格式）"""
    
    def __init__(self, target_character: str, aliases: Optional[List[str]] = None):
        self.target = target_character
        self.aliases = aliases or []
        self.all_names = [target_character] + self.aliases
        self.samples = []
    
    def build_from_extractions(self, dialogues: List[DialogueExtraction]):
        """从LLM抽取结果构建训练样本"""
        # 按顺序构建对话对
        for i in range(1, len(dialogues)):
            current = dialogues[i]
            prev = dialogues[i-1]
            
            # 只保留目标角色的回复
            if not self._is_target(current.character):
                continue
            
            # 构造instruction（对方的上一句话或上下文）
            input = prev.content
            
            # 如果有动作描述，加到output里更自然
            output = current.content
            if current.action and current.emotion:
                # 可选：在metadata中保留，或加到output前
                pass
            
            sample = {
                "input": input,
                "output": output,
                "meta": {
                    "character": current.character,
                    "emotion": current.emotion,
                    "action": current.action,
                    "prev_speaker": prev.character
                }
            }
            self.samples.append(sample)
    
    def build_multi_turn(self, dialogues: List[DialogueExtraction], window_size: int = 3):
        """
        构建多轮对话（instruction包含前N轮）
        适合角色扮演需要上下文记忆的场景
        """
        for i in range(len(dialogues)):
            if not self._is_target(dialogues[i].character):
                continue
            
            # 收集上文（最多window_size轮）
            context_lines = []
            start = max(0, i - window_size)
            
            for j in range(start, i):
                speaker = dialogues[j].character
                content = dialogues[j].content
                context_lines.append(f"{speaker}: {content}")
            
            if context_lines:
                input = "\n".join(context_lines)
                
                self.samples.append({
                    "input": input,
                    "output": dialogues[i].content,
                    "meta": {
                        "turn_count": len(context_lines),
                        "current_emotion": dialogues[i].emotion
                    }
                })
    
    def _is_target(self, name: str) -> bool:
        """检查是否目标角色（支持模糊匹配）"""
        name = name.lower()
        return any(alias.lower() in name or name in alias.lower() for alias in self.all_names)
    
    def deduplicate(self):
        """去重"""
        seen = set()
        unique = []
        for s in self.samples:
            if s["output"] not in seen:
                seen.add(s["output"])
                unique.append(s)
        self.samples = unique
    
    def export(self, filepath: str):
        """导出Alpaca格式（与你图片一致）"""
        data = [{
            "input": s["input"],
            "output": s["output"]
        } for s in self.samples]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"Exported {len(data)} samples to {filepath}")
    
    def preview(self, n: int = 3):
        """预览"""
        print(f"\n=== {self.target} Samples ===")
        for s in self.samples[:n]:
            print(f"\nInput: {s['input'][:100]}...")
            print(f"Output: {s['output'][:100]}...")
            if s['meta'].get('emotion'):
                print(f"Emotion: {s['meta']['emotion']}")

# ==================== 4. 完整Pipeline ====================

def process_novel(novel_path: str, target_character: str, aliases: List[str], output_path: str):
    """完整处理流程"""
    
    # 1. 读取并切分
    print("Step 1: Chunking text...")
    with open(novel_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    chunker = TextChunker(max_chunk_size=3500, overlap_size=300)
    chunks = chunker.chunk(text)
    print(f"Split into {len(chunks)} chunks")
    
    # 2. LLM抽取（这里用OpenAI示例，可换成DeepSeek/Claude等）
    print("Step 2: Extracting dialogues with LLM...")
    extractor = LLMDialogueExtractor(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("MODEL_NAME")  
    )
    
    dialogues = extractor.extract_all(chunks, max_workers=3, delay=0.5)
    print(f"Total extracted: {len(dialogues)} dialogues")
    
    # 3. 构建数据集
    print("Step 3: Building dataset...")
    builder = CharacterDatasetBuilder(target_character, aliases)
    
    # 可选：单轮或双轮
    # builder.build_from_extractions(dialogues)  # 单轮
    builder.build_multi_turn(dialogues, window_size=2)  # 双轮上下文
    
    builder.deduplicate()
    builder.export(output_path)
    builder.preview()

# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 处理单文件
    process_novel(
        novel_path="./西游记.txt",
        target_character="孙悟空",
        aliases=["行者", "大圣", "悟空", "猴哥", "弼马温"],
        output_path="sunwukong_alpaca.json"
    )
    
    # 批量处理多个角色
    characters = [
        {"name": "孙悟空", "aliases": ["行者", "大圣"], "output": "wukong.json"},
        {"name": "猪八戒", "aliases": ["八戒", "呆子"], "output": "bajie.json"},
        {"name": "唐僧", "aliases": ["师父", "长老"], "output": "tangseng.json"}
    ]
    
    for char in characters:
        print(f"\nProcessing {char['name']}...")
        process_novel("西游记.txt", char["name"], char["aliases"], char["output"])