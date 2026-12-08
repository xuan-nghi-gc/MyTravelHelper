import time
import streamlit as st
from travel_nlp import LocalModels, analyze_review, analyze_request, MAX_CHARS

st.set_page_config(page_title='MyTravelHelper', page_icon='🧳', layout='wide')
@st.cache_resource
def get_engine():
    return LocalModels()

st.title('🧳 MyTravelHelper')
st.caption('Travel text analysis · Hugging Face Transformers · CPU · No paid API')
st.markdown('Phân tích đánh giá du lịch hoặc yêu cầu của khách. Kết quả là dự đoán NLP, không phải tư vấn đặt chỗ thực tế.')
mode = st.sidebar.radio('Chức năng', ['Phân tích đánh giá', 'Phân tích yêu cầu'])
st.sidebar.info('Lần đầu có thể cần tải trọng số. Nên thử tiếng Anh trước; tiếng Việt chưa được xác nhận chất lượng NER.')
threshold = st.sidebar.slider('Ngưỡng chủ đề', 0.0, 1.0, 0.5, 0.05) if mode == 'Phân tích đánh giá' else 0.5
sample = 'The room was clean, but the service was terrible. The breakfast was delicious and the price was reasonable.' if mode == 'Phân tích đánh giá' else 'Find me a hotel in Paris tomorrow at 9 am for $100.'
with st.form('analysis'):
    text = st.text_area('Nhập văn bản', value=sample, max_chars=MAX_CHARS, height=160, key=mode)
    submitted = st.form_submit_button('Phân tích', type='primary')
if submitted:
    st.session_state.pop('result', None)
    try:
        start = time.perf_counter()
        with st.spinner('Đang tải hoặc chạy mô hình trên CPU...'):
            engine = get_engine()
            result = analyze_review(text, engine, threshold) if mode == 'Phân tích đánh giá' else analyze_request(text, engine)
        st.session_state['result'] = (mode, result, time.perf_counter()-start, text)
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error('Không thể chạy mô hình. Kiểm tra mạng, thư viện, RAM và log terminal.')
        st.exception(exc)
if 'result' in st.session_state and st.session_state['result'][0] == mode:
    _, result, elapsed, analyzed_text = st.session_state['result']
    st.caption(f'Thời gian thực tế lần phân tích: {elapsed:.2f} giây (có thể gồm tải/nạp mô hình)')
    st.write('Văn bản đã phân tích:', analyzed_text)
    if mode == 'Phân tích đánh giá':
        s = result['sentiment']
        st.metric('Cảm xúc tổng thể', s['label'], f"Score {s['score']:.1%}", delta_color='off')
        st.subheader('Điểm theo nhãn cảm xúc')
        st.bar_chart([{'label': k, 'score': v} for k, v in s['scores'].items()], x='label', y='score')
        st.subheader('Cảm xúc theo khía cạnh')
        if result['aspects']:
            st.dataframe([{'Khía cạnh': a['aspect'], 'Cảm xúc': a['sentiment'], 'Bằng chứng': ' | '.join(e['evidence'] for e in a['evidence'])} for a in result['aspects']], hide_index=True)
        else:
            st.info('Không tìm thấy từ khóa khía cạnh rõ ràng.')
        st.subheader('Chủ đề được phát hiện')
        if result['topics']['topics']:
            st.dataframe(result['topics']['topics'], hide_index=True)
        else:
            st.info('Không có chủ đề vượt ngưỡng.')
        with st.expander('Điểm tất cả chủ đề'):
            st.dataframe(result['topics']['all_scores'], hide_index=True)
    else:
        intent = result['intent']
        st.metric('Ý định', intent['label'], f"Score {intent['score']:.1%}", delta_color='off')
        if intent['uncertain']:
            st.warning('Mô hình chưa chắc chắn; cần người dùng xác nhận.')
        st.subheader('Thực thể trích xuất')
        if result['entities']:
            st.dataframe(result['entities'], hide_index=True)
        else:
            st.info('Không phát hiện thực thể.')
        with st.expander('Xếp hạng ý định'):
            st.dataframe(intent['ranking'], hide_index=True)
    with st.expander('Kết quả JSON'):
        st.json(result)
st.caption('Score không phải xác suất đã hiệu chuẩn. ABSA dựa trên từ khóa và mệnh đề; có thể sai với câu phức tạp.')
