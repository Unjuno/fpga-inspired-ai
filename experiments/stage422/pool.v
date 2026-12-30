// Six logical FIFOs share S descriptors. An optional spare keeps allocation
// independent of the released index without increasing admission capacity.
module window #(parameter S=12, parameter EXTRA=0)(
    input clk,input reset,input push,input [9:0] item,output ready,
    output issue,output [9:0] picked,input done,input [2:0] retired);
localparam N=S+EXTRA, P=$clog2(N);
reg [6:0] ids[0:N-1];
reg [P-1:0] link[0:N-1];
reg [P-1:0] head[0:5],tail[0:5];
reg [5:0] busy,present;
reg [2:0] turn;
reg [N-1:0] available;
wire [2:0] incoming=item[2:0];
wire [5:0] eligible=present & ~busy;
wire [5:0] upper=eligible & (6'b111111 << turn);
wire [5:0] candidates=|upper ? upper : eligible;
wire [2:0] winner=candidates[0] ? 0 : candidates[1] ? 1 :
                  candidates[2] ? 2 : candidates[3] ? 3 : candidates[4] ? 4 : 5;
wire [P-1:0] released=head[winner];
assign issue=|eligible;
assign picked={ids[released],winner};
reg [P-1:0] free_index;
integer i;
always @* begin
    free_index=0;
    for(i=N-1;i>=0;i=i-1)
        if(available[i]) free_index=i;
end
wire [P-1:0] allocated=EXTRA || (|available) ? free_index : released;
reg [P:0] used;
assign ready=(EXTRA ? used<S : |available) || issue;
wire add=push && ready;
wire last=head[winner]==tail[winner];
wire replace_last=issue && winner==incoming && last;
always @(posedge clk) begin
    if(reset) begin
        busy<=0; turn<=0; present<=0;
        available<={N{1'b1}}; used<=0;
    end else begin
        used<=used+add-issue;
        if(done) busy[retired]<=0;
        if(issue) begin
            busy[winner]<=1;
            turn<=winner==5 ? 0 : winner+1'b1;
            available[released]<=1;
            if(last) present[winner]<=0;
            else head[winner]<=link[released];
        end
        if(add) begin
            available[allocated]<=0;
            ids[allocated]<=item[9:3];
            if(!present[incoming] || replace_last) head[incoming]<=allocated;
            else link[tail[incoming]]<=allocated;
            present[incoming]<=1;
            tail[incoming]<=allocated;
        end
    end
end
endmodule
