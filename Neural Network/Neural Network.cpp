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

using namespace std;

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

vector<EmbRow> embeddingMatrix;
vector<PosEmbRow> positionMatrix;
vector<Xrow> XMatrix;
vector<vector<float>> WeightMatrixQ;
vector<vector<float>> WeightMatrixK;
vector<vector<float>> WeightMatrixV;

vector<vector<float>> QMatrix;
vector<vector<float>> KMatrix;
vector<vector<float>> VMatrix;

unordered_map<char, int> CharacterTokens;
vector<char> TokensToCharacter;
string book;

vector<int> BookTokens;

const int ContextLength = 8;
const int BatchSize = 4;
const int DimensionSize = 4;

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
        float x1 = dist(gen);
        float x2 = dist(gen);
        float x3 = dist(gen);
        WeightMatrixQ.push_back({x1,x2,x3});
    }
    for (int r = 0; r < 4; r++) {
        float x1 = dist(gen);
        float x2 = dist(gen);
        float x3 = dist(gen);
        WeightMatrixK.push_back({x1,x2,x3});
    }
    for (int r = 0; r < 4; r++) {
        float x1 = dist(gen);
        float x2 = dist(gen);
        float x3 = dist(gen);
        WeightMatrixV.push_back({x1,x2,x3});
    }
}
void InitializingQKVMatrices(){
    for (int r = 0; r < 8; r++) {
        float x1 = 0.0f;
        float x2 = 0.0f;
        float x3 = 0.0f;
        QMatrix.push_back({x1,x2,x3});
    }
    for (int r = 0; r < 8; r++) {
        float x1 = 0.0f;
        float x2 = 0.0f;
        float x3 = 0.0f;
        KMatrix.push_back({x1,x2,x3});
    }
    for (int r = 0; r < 8; r++) {
        float x1 = 0.0f;
        float x2 = 0.0f;
        float x3 = 0.0f;
        VMatrix.push_back({x1,x2,x3});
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

void XMatrixValues(int pos, int dim, int TokenID){
    XMatrix[pos].dim[dim] = embeddingMatrix[TokenID].dim[dim] + positionMatrix[pos].dim[dim];
}

int main()
{

    ReadingTrainingText();
    AssigningCharTokens();
	TokenizeBook();
    Decoding(BookTokens);
    EmbeddingMatrix();
    InitializingQKVWeightMatrices();
    InitializingQKVMatrices();
    
	cout << "Vocabulary size: " << CharacterTokens.size() << endl;
    cout << "Book token count: " << BookTokens.size() << endl;
    vector<vector<int>> xb = Batching_Sequence();

    for (int i = 0; i < ContextLength; i++) {
        PositionalEncoding(i);
    }

    XMatrix.resize(ContextLength);

    for (int b = 0; b < BatchSize; b++) {          // batch dimension
        for (int t = 0; t < ContextLength; t++) {  // time dimension
            int TokenID = xb[b][t];
            for (int i = 0; i < DimensionSize; i++){
                XMatrixValues(t, i, TokenID);
            }
            for(int j = 0; j < 3; j++){
                QMatrix[t][j] = 0.0f;
                KMatrix[t][j] = 0.0f;
                VMatrix[t][j] = 0.0f;
                for (int d = 0; d < 4; d++){
                    QMatrix[t][j] += XMatrix[t].dim[d] * WeightMatrixQ[d][j];
                    KMatrix[t][j] += XMatrix[t].dim[d] * WeightMatrixK[d][j];
                    VMatrix[t][j] += XMatrix[t].dim[d] * WeightMatrixV[d][j];
                }
            }
        }
    }




    return 0;
}

