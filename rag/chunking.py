import re
import hashlib
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
def markdown_sections(text):
    stack, body, sections = [], [], []
    def flush():
        value = "\n".join(body).strip()
        if value: sections.append({"section": " > ".join(stack) or "General", "text": value})
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            flush(); body.clear()
            level, title = len(match.group(1)), match.group(2).strip()
            stack = stack[:level-1]; stack.append(title)
        else: body.append(line)
    flush()
    return sections or [{"section":"General","text":text.strip()}]
def split_long(text, size):
    parts, start = [], 0
    while start < len(text):
        end = min(start+size, len(text))
        if end < len(text):
            floor = start + int(size*.65)
            boundary = max(text.rfind(x, floor, end) for x in ("\n",". ","? ","! ","; "," "))
            if boundary > start: end = boundary+1
        part = text[start:end].strip()
        if part: parts.append(part)
        if end >= len(text): break
        start = end
    return parts
def chunk_documents(documents, chunk_size=900, overlap=120):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    result=[]
    for doc in documents:
        index=0
        for section in markdown_sections(doc["text"]):
            paras=[p.strip() for p in re.split(r"\n\s*\n",section["text"]) if p.strip()]
            units=[x for p in paras for x in split_long(p,chunk_size)]
            current=""
            for unit in units:
                candidate=f"{current}\n\n{unit}" if current else unit
                if len(candidate)<=chunk_size:
                    current=candidate; continue
                if current:
                    index+=1; result.append(make_chunk(doc,section,current,index))
                prefix=current[-overlap:].strip() if overlap and current else ""
                current=f"{prefix}\n\n{unit}" if prefix else unit
                if len(current)>chunk_size:
                    pieces=split_long(current,chunk_size)
                    for piece in pieces[:-1]:
                        index+=1; result.append(make_chunk(doc,section,piece,index))
                    current=pieces[-1]
            if current.strip():
                index+=1; result.append(make_chunk(doc,section,current.strip(),index))
    return result
def make_chunk(doc,section,body,index):
    text=f"Document: {doc['name']}\nSection: {section['section']}\n\n{body}"
    cid=hashlib.sha1(f"{doc['source']}::{index}::{section['section']}".encode()).hexdigest()
    return {"id":cid,"text":text,"source":doc["source"],"name":doc["name"],
            "section":section["section"],"category":doc.get("category","general"),
            "file_type":doc.get("file_type","md"),"chunk_index":index}
