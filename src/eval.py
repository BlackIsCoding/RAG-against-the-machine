class Eval:
    
    @staticmethod
    def compute_iou(reference, chunk):
        intersection = max(0,
                           min(reference['last_character_index'],
                           chunk['last_character_index']
                           ) - max(reference['first_character_index'], chunk['first_character_index']))
        union = max(reference['last_character_index'],
                    chunk['last_character_index']) - min(reference['first_character_index'],
                                                          chunk['first_character_index'])
        return intersection / union if union > 0 else 0.0


    def check_chunks(self, reference, chunks):
        for chunk in chunks:
            if reference['file_path'] != chunk['file_path']:
                continue
            iou = self.compute_iou(reference, chunk)
            if iou >= 0.05:
                return True
        return False

    def evaluate(self, retrieved_sources, ground_truth_dataset):
        count = 0
        for i, question in enumerate(ground_truth_dataset['rag_questions']):
            gt_chunk = question['sources'][0]
            retv_chunks = retrieved_sources['search_results'][i]['retrieved_sources']
            if self.check_chunks(gt_chunk, retv_chunks):
                count +=1
        return (count / len(ground_truth_dataset['rag_questions'])) * 100