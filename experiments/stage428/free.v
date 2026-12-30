// Queue links and the free list share the same pointer memory.
// On simultaneous dequeue and enqueue, pass the released slot directly
// to the incoming queue. The free list then needs no write.
module window #(parameter S=12, parameter LAZY=0)(
    input clk,input reset,input push,input [9:0] item,output ready,
    output issue,output [9:0] picked,input done,input [2:0] retired);
localparam P=$clog2(S);
reg [6:0] ids[0:S-1];
reg [P-1:0] link[0:S-1];
reg [P-1:0] head[0:5],tail[0:5];
reg [5:0] busy,present;
reg [2:0] turn;
reg [P-1:0] first;
reg [P:0] used,virgin;
wire [2:0] incoming=item[2:0];
wire [5:0] eligible=present & ~busy;
wire [5:0] upper=eligible & (6'b111111 << turn);
wire [5:0] candidates=|upper ? upper : eligible;
wire [2:0] winner=candidates[0] ? 0 : candidates[1] ? 1 :
                  candidates[2] ? 2 : candidates[3] ? 3 : candidates[4] ? 4 : 5;
wire [P-1:0] released=head[winner];
assign issue=|eligible;
assign picked={ids[released],winner};
assign ready=used<S || issue;
wire add=push && ready;
wire last=head[winner]==tail[winner];
wire replace_last=issue && winner==incoming && last;
wire fresh=LAZY && used==virgin;
wire [P-1:0] allocated=issue ? released : fresh ? virgin[P-1:0] : first;
integer i;
always @(posedge clk) begin
    if(reset) begin
        busy<=0; turn<=0; present<=0;
        first<=0; used<=0; virgin<=LAZY ? 0 : S;
        if(!LAZY) for(i=0;i<S;i=i+1) link[i]<=i==S-1 ? 0 : i+1;
    end else begin
        used<=used+add-issue;
        if(done) busy[retired]<=0;
        if(issue) begin
            busy[winner]<=1;
            turn<=winner==5 ? 0 : winner+1'b1;
            if(last) present[winner]<=0;
            else head[winner]<=link[released];
        end
        if(add) begin
            if(!issue) begin
                if(fresh) virgin<=virgin+1'b1;
                else first<=link[first];
            end
            ids[allocated]<=item[9:3];
            if(!present[incoming] || replace_last) head[incoming]<=allocated;
            else link[tail[incoming]]<=allocated;
            present[incoming]<=1;
            tail[incoming]<=allocated;
        end else if(issue) begin
            link[released]<=first;
            first<=released;
        end
    end
end
endmodule
