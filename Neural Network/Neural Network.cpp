#include <iostream>
#include <random>
//#include <filesystem>
#include <fstream>
#include <cmath>
#include <vector>
//#include <cstdint>
//#include <algorithm>
#include <unordered_map>
#include <string>
//#include <array>
#include <utility>
//#include <iomanip>

using namespace std;

const int ContextLength = 8;
const int BatchSize = 4;
const int DimensionSize = 4;

struct EmbRow{
    int token;
    float dim[4];
};
struct PosEmbRow{
    int pos;
    float dim[4];
};
struct Xrow{
    int pos;
    float dim[4];
};
struct XQKVMatrices{
    vector<float> values;
};
struct SoftmaxMatrix{
    vector<float> values;
};

vector<EmbRow> embeddingMatrix;
vector<PosEmbRow> positionMatrix;
vector<vector<XQKVMatrices>> XMatrix;
vector<vector<float>> WeightMatrixQ;
vector<vector<float>> WeightMatrixK;
vector<vector<float>> WeightMatrixV;
vector<vector<float>> WeightMatrixO;

vector<vector<XQKVMatrices>> QMatrix;
vector<vector<XQKVMatrices>> KMatrix;
vector<vector<XQKVMatrices>> VMatrix;

vector<vector<SoftmaxMatrix>> SMatrix0;
vector<vector<SoftmaxMatrix>> SMatrix1;

vector<vector<XQKVMatrices>> HeadOut0(
    BatchSize, vector<XQKVMatrices>(ContextLength, {{0.0f, 0.0f, 0.0f}})
);
vector<vector<XQKVMatrices>> HeadOut1(
    BatchSize, vector<XQKVMatrices>(ContextLength, {{0.0f, 0.0f, 0.0f}})
);

vector<vector<XQKVMatrices>> Concat(
    BatchSize, vector<XQKVMatrices>(ContextLength, {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}})
);

vector<vector<XQKVMatrices>> Multihead(
    BatchSize, vector<XQKVMatrices>(ContextLength, {{0.0f, 0.0f, 0.0f, 0.0f}})
);

float scale = sqrtf(3.0f); // dk = 3

unordered_map<char, int> CharacterTokens;
vector<char> TokensToCharacter;
string book;

vector<int> BookTokens;

mt19937 gen(42);
normal_distribution<float> dist(0.0f, 0.02f);


pair<vector<vector<int>>, vector<vector<int>>> get_batch( const string& split, const vector<int>& trainingData, const vector<int>& valData){
    const vector<int>& data = (split == "train") ? trainingData : valData;

    uniform_int_distribution<int> dist(0, data.size() - ContextLength - 1);

    vector<vector<int>> x;
    vector<vector<int>> y;

    for (int b = 0; b < BatchSize; b++) {
        int i = dist(gen); // Pick one random starting index

        // cut data and add to 2D vector x
        x.emplace_back(data.begin() + i, data.begin() + i + ContextLength);

        // cut data and add to 2D vector y
        y.emplace_back(data.begin() + i + 1, data.begin() + i + ContextLength + 1);
    }

    return {x, y};
}

void TokenizeBook(){
    for (char character : book){
        auto token = CharacterTokens.find(character);

        if (token != CharacterTokens.end())
        {
            BookTokens.push_back(token->second);
        }
    }
}

void AssigningCharTokens()
{
    int index = 0;

    for (char character : book)
    {
        if (CharacterTokens.find(character) == CharacterTokens.end())
        {
            CharacterTokens[character] = index;
            TokensToCharacter.push_back(character);

            index++;
        }
    }
}

string Decoding(const vector<int>& tokens){
    string decoded;

    for (int token : tokens){
        decoded += TokensToCharacter[token];
    }

    return decoded;
}

void ReadingTrainingText()
{
    ifstream my_file("training.txt");

    if (!my_file.is_open()) {
        cerr << "Error: Could not open the file." << endl;
        return;
    }

    book.assign(
        (istreambuf_iterator<char>(my_file)),
        istreambuf_iterator<char>()
    );

    my_file.close();
}

void EmbeddingMatrix(){

    embeddingMatrix.resize(CharacterTokens.size()); //if using resize dont use push back that'll append instead of replacing

    for (const auto& token : CharacterTokens){
        int tokenID = token.second;

        float dim1 = dist(gen);
        float dim2 = dist(gen);
        float dim3 = dist(gen);
        float dim4 = dist(gen);

        embeddingMatrix[tokenID] = {tokenID, {dim1, dim2, dim3, dim4}};
    }
}

void InitializingQKVWeightMatrices(){
    for (int r = 0; r < 4; r++) {
        vector<float> rowQ(6), rowK(6), rowV(6);
        for (int c = 0; c < 6; c++) {
            rowQ[c] = dist(gen);
            rowK[c] = dist(gen);
            rowV[c] = dist(gen);
        }
        WeightMatrixQ.push_back(rowQ);
        WeightMatrixK.push_back(rowK);
        WeightMatrixV.push_back(rowV);
    }
}
void InitializingOWeightMatrix(){
    for (int r = 0; r < 6; r++) {
        vector<float> rowO(4);
        for (int c = 0; c < 4; c++) {
            rowO[c] = dist(gen);
        }
        WeightMatrixO.push_back(rowO);
    }
}
void InitializingQKVMatrices(int bsize, int Clen) {
    for (int b = 0; b < bsize; b++) {
        vector<XQKVMatrices> Xrow, Qrow, Krow, Vrow;
        for (int c = 0; c < Clen; c++) {
            Xrow.push_back({{0.0f, 0.0f, 0.0f, 0.0f}});
            Qrow.push_back({{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}});
            Krow.push_back({{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}});
            Vrow.push_back({{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}});
        }
        XMatrix.push_back(Xrow);
        QMatrix.push_back(Qrow);
        KMatrix.push_back(Krow);
        VMatrix.push_back(Vrow);
    }
}
void IntializingSoftmaxMatrix(int bsize, int Clen) {
    for (int b = 0; b < bsize; b++) {
        vector<SoftmaxMatrix> Srow0(Clen, {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}});
        vector<SoftmaxMatrix> Srow1(Clen, {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}});
        SMatrix0.push_back(Srow0);
        SMatrix1.push_back(Srow1); // Fixed: pushed to SMatrix1 instead of SMatrix0
    }
}

vector<vector<int>> Batching_Sequence(){
    int n = static_cast<int>(BookTokens.size() * 0.9);
    vector<int> trainingData(BookTokens.begin(), BookTokens.begin()+n);
    vector<int> valData(BookTokens.begin()+n, BookTokens.end());

    auto batch = get_batch("train", trainingData, valData);
    vector<vector<int>> xb = batch.first;
    vector<vector<int>> yb = batch.second;


    for (int b = 0; b < BatchSize; b++) {          // batch dimension
        for (int t = 0; t < ContextLength; t++) {  // time dimension
            
            vector<int> context(xb[b].begin(), xb[b].begin() + t + 1);
            
            int target = yb[b][t];

            cout << "when input is [";
            for (size_t k = 0; k < context.size(); k++) {
                cout << context[k] << (k + 1 < context.size() ? ", " : "");
            }
            cout << "] the target: " << target << "\n";
        }
    }

    return xb;
}

void PositionalEncoding(int pos){
    float dim1 = sin(pos);
    float dim2 = cos(pos);
    float dim3 = sin(pos/100.0f);
    float dim4 = cos(pos/100.0f);

    positionMatrix.push_back({pos, {dim1, dim2, dim3, dim4}});
}

void XMatrixValues(int b, int pos, int dim, int TokenID){
    XMatrix[b][pos].values[dim] = embeddingMatrix[TokenID].dim[dim] + positionMatrix[pos].dim[dim];
}

int main()
{

    ReadingTrainingText();
    AssigningCharTokens();
    TokenizeBook();
    //Decoding(BookTokens);
    EmbeddingMatrix();
    InitializingQKVWeightMatrices();
    InitializingOWeightMatrix();
    InitializingQKVMatrices(BatchSize, ContextLength);
    IntializingSoftmaxMatrix(BatchSize, ContextLength);
    
    cout << "Vocabulary size: " << CharacterTokens.size() << endl;
    cout << "Book token count: " << BookTokens.size() << endl;
    vector<vector<int>> xb = Batching_Sequence();

    for (int i = 0; i < ContextLength; i++) {
        PositionalEncoding(i);
    }

    for (int b = 0; b < BatchSize; b++) {          // batch dimension
        for (int t = 0; t < ContextLength; t++) {  // time dimension
            int TokenID = xb[b][t];
            for (int i = 0; i < DimensionSize; i++){
                XMatrixValues(b, t, i, TokenID);
            }
            for(int j = 0; j < 6; j++){
                QMatrix[b][t].values[j] = 0.0f;
                KMatrix[b][t].values[j] = 0.0f;
                VMatrix[b][t].values[j] = 0.0f;
                for (int d = 0; d < 4; d++){
                    QMatrix[b][t].values[j] += XMatrix[b][t].values[d] * WeightMatrixQ[d][j];
                    KMatrix[b][t].values[j] += XMatrix[b][t].values[d] * WeightMatrixK[d][j];
                    VMatrix[b][t].values[j] += XMatrix[b][t].values[d] * WeightMatrixV[d][j];
                }
            }
        }
    }

    //Attention 0
    for (int b = 0; b < BatchSize; b++) {
        for (int t = 0; t < ContextLength; t++) {
        
            float max_score = -1e9f; //LImiting the scores
            for (int k = 0; k <= t; k++) {
                float dot = 0.0f; //Making these 0 at start
                for (int j = 0; j < 3; j++) { // HeadDim = 3
                    dot += QMatrix[b][t].values[j] * KMatrix[b][k].values[j];
                }
                float scaled_score = dot / scale;
                SMatrix0[b][t].values[k] = scaled_score;
                if (scaled_score > max_score) max_score = scaled_score;
            }

            float sum_exp = 0.0f; //Sum at bgning is 0
            for (int k = 0; k <= t; k++) {
                SMatrix0[b][t].values[k] = expf(SMatrix0[b][t].values[k] - max_score);
                sum_exp += SMatrix0[b][t].values[k];
            }
            for (int k = 0; k < ContextLength; k++) {
                if (k <= t) {
                    SMatrix0[b][t].values[k] /= sum_exp;
                } else {
                    SMatrix0[b][t].values[k] = 0.0f; // Future is unseen :p
                }
            }

            for (int j = 0; j < 3; j++) {
                HeadOut0[b][t].values[j] = 0.0f;
                for (int k = 0; k <= t; k++) {
                    HeadOut0[b][t].values[j] += SMatrix0[b][t].values[k] * VMatrix[b][k].values[j];
                }
            }
        }
    }
    //Attention 1
    for (int b = 0; b < BatchSize; b++) {
        for (int t = 0; t < ContextLength; t++) {
        
            float max_score = -1e9f; //LImiting the scores
            for (int k = 0; k <= t; k++) {
                float dot = 0.0f; //Making these 0 at start
                for (int j = 0; j < 3; j++) { // HeadDim = 3
                    dot += QMatrix[b][t].values[j+3] * KMatrix[b][k].values[j+3];
                }
                float scaled_score = dot / scale;
                SMatrix1[b][t].values[k] = scaled_score;
                if (scaled_score > max_score) max_score = scaled_score;
            }

            float sum_exp = 0.0f; //Sum at bgning is 0
            for (int k = 0; k <= t; k++) {
                SMatrix1[b][t].values[k] = expf(SMatrix1[b][t].values[k] - max_score);
                sum_exp += SMatrix1[b][t].values[k];
            }
            for (int k = 0; k < ContextLength; k++) {
                if (k <= t) {
                    SMatrix1[b][t].values[k] /= sum_exp;
                } else {
                    SMatrix1[b][t].values[k] = 0.0f; // Future is unseen :p
                }
            }

            for (int j = 0; j < 3; j++) {
                HeadOut1[b][t].values[j] = 0.0f;
                for (int k = 0; k <= t; k++) {
                    HeadOut1[b][t].values[j] += SMatrix1[b][t].values[k] * VMatrix[b][k].values[j+3];
                }
            }
        }
    }

    for (int b = 0; b < BatchSize; b++) {
        for (int t = 0; t < ContextLength; t++) {
            for (int j = 0; j < 3; j++) {
                Concat[b][t].values[j] = HeadOut0[b][t].values[j]; //First 3 rows 
                Concat[b][t].values[j+3] = HeadOut1[b][t].values[j]; //last 3 rows
            }
        }
    }

    for (int b = 0; b < BatchSize; b++) {
        for (int t = 0; t < ContextLength; t++) {
            for (int j = 0; j < 4; j++) {
                float sum = 0.0f;
                for (int k = 0; k < 6; k++){
                    sum += Concat[b][t].values[k] * WeightMatrixO[k][j];
                }
                Multihead[b][t].values[j] = sum;
            }
        }
    }


    //Multihead Attention
    //Mh(Q,K,V) = Concat(head0...headn)W^o
    //where head0 = Attention(QWq,KWk,VWv)

    return 0;
}