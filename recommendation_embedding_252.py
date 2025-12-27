import pandas as pd
from urllib import request
# 获取播放列表数据集文件
data = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/train.txt')
# 解析播放列表数据集文件。跳过前两行，因为它们只包含元数据
lines = data.read().decode("utf-8").split('\n')[2:]
# 删除只有一首歌的播放列表
playlists = [s.rstrip().split() for s in lines if len(s.split()) > 1]
# 加载歌曲元数据
songs_file = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/song_hash.txt')
songs_file = songs_file.read().decode("utf-8").split('\n')
songs = [s.rstrip().split('\t') for s in songs_file]
songs_df = pd.DataFrame(data=songs, columns = ['id', 'title', 'artist'])
songs_df = songs_df.set_index('id')

print( 'Playlist #1:\n ', playlists[0], '\n')
print( 'Playlist #2:\n ', playlists[1], '\n')
print( 'Playlist #3:\n ', playlists[2], '\n')

#让我们训练这个模型：
from gensim.models import Word2Vec
# 训练我们的word2vec模型
model = Word2Vec(
    playlists,
    vector_size=32,
    window=20,
    negative=50,
    min_count=1,
    workers=4
)

# 通常推荐的配置
# model = Word2Vec(
#     sentences=playlists,       # 输入数据
#     vector_size=100,           # 向量维度（常用100-300）
#     window=5,                  # 上下文窗口（常用5-10）
#     min_count=5,               # 过滤低频词
#     workers=4,                 # 根据CPU核心数设置
#     sg=0,                      # 0=CBOW（训练快，适合大数据）
#                               # 1=Skip-gram（精度高，适合小数据）
#     hs=0,                      # 0=负采样（常用）
#     negative=5,                # 负采样数量（常用5-20）
#     epochs=5                   # 训练轮数
# )
# 训练需要一两分钟的时间，最终会为每首歌曲计算出嵌入向量。现在我们可以像之前处理
# 词语一样，使用这些嵌入向量来寻找相似的歌曲：

import numpy as np
def print_recommendations(song_id):
    similar_songs = np.array(
    model.wv.most_similar(positive=str(song_id),topn=5))[:,0]
    return songs_df.iloc[similar_songs]

# 提取推荐结果
similar_songs = print_recommendations(2172)

print(songs_df.iloc[2172])
print(similar_songs)
print("\n")

print(songs_df.iloc[3822])
similar_songs = print_recommendations(3822)
print(similar_songs)
