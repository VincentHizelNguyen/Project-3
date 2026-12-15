import math
def recall_at_k(ranked,relevant,k):
    relevant=set(relevant)
    return len(set(ranked[:k])&relevant)/len(relevant) if relevant else 0.0
def mrr(ranked,relevant):
    relevant=set(relevant)
    for rank,item in enumerate(ranked,1):
        if item in relevant:return 1.0/rank
    return 0.0
def ndcg_at_k(ranked,relevant,k):
    relevant=set(relevant)
    dcg=sum(1/math.log2(rank+1) for rank,item in enumerate(ranked[:k],1) if item in relevant)
    ideal=min(len(relevant),k)
    idcg=sum(1/math.log2(rank+1) for rank in range(1,ideal+1))
    return dcg/idcg if idcg else 0.0
